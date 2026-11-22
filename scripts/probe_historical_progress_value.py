"""Fixed 4/8/16 completed tool-batch historical prefix diagnostics."""
import json
import os
import re
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path('/cpfs01/pnx/power_agent')
AUDIT = ROOT / 'artifacts/onpolicy_value_training_audit_20261011.json'
EARLY = ROOT / 'artifacts/historical_semantic_value_20261011.json'
EARLY_CACHE = ROOT / 'artifacts/historical_semantic_value_20261011.npy'
MODEL = Path('/cpfs01/models/Qwen/Qwen3-Embedding-4B')
OUTPUT = ROOT / 'artifacts/historical_progress_value_20261011.json'
CACHE = ROOT / 'artifacts/historical_progress_value_20261011.npy'
CUTPOINTS = [4, 8, 16]


def save(report):
    report['updated_at'] = datetime.now(timezone.utc).isoformat()
    OUTPUT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')


def public_prefixes(rows):
    prefixes = []; schema = defaultdict(int)
    for row in rows:
        document = json.loads(Path(row['trajectory']).read_text())
        history = []; completed = 0; decode = 0; missing_decode = 0
        submitted_calls = 0; executed_chars = 0; observation_chars = 0
        for index, step in enumerate(document['steps']):
            if step.get('source') != 'agent':
                continue
            metrics = step.get('metrics') or {}
            count = metrics.get('completion_tokens')
            if count is None and metrics.get('completion_token_ids'):
                count = len(metrics['completion_token_ids'])
            if count is None:
                missing_decode += 1
            else:
                decode += count
            calls = step.get('tool_calls') or []
            observations = (step.get('observation') or {}).get('results', [])
            schema['agent_steps'] += 1
            schema['merged_observation_without_call_id'] += int(bool(observations) and all(not x.get('source_call_id') for x in observations))
            commands = '\n'.join(str(c.get('arguments', {}).get('keystrokes', '')) for c in calls)
            observed = '\n'.join(str(x.get('content', '')) for x in observations)
            if not observed.strip():
                schema['no_actual_public_observation'] += 1
                continue
            submitted_calls += len(calls)
            executed_chars += len(commands); observation_chars += len(observed)
            history.append('[SUBMITTED COMMAND BATCH]\n' + commands + '\n[ACTUAL PUBLIC OBSERVATION]\n' + observed)
            meaningful = any(str(c.get('arguments', {}).get('keystrokes', '')).strip() for c in calls)
            if not meaningful:
                schema['empty_or_poll_batch'] += 1
                continue
            completed += 1
            if completed not in CUTPOINTS:
                continue
            whole = '\n'.join(history)
            visible_tail = whole[-12000:]
            lower = visible_tail.lower()
            prefixes.append(dict(record_id=row['record_id'], task=row['task'], fold=row['task_group_fold'],
                historical_reward=row['historical_reward'], cutpoint=completed,
                cut_step_index=index, cut_step_id=step.get('step_id'),
                history_tail=visible_tail, all_visible_history_characters=len(whole),
                history_truncated_characters=max(0, len(whole)-12000),
                numeric=[submitted_calls, executed_chars, observation_chars, decode,
                    lower.count('error'), lower.count('traceback'), lower.count('not found'), lower.count('failed'),
                    completed, missing_decode],
                recorded_decode_tokens_so_far=decode, steps_missing_decode_usage=missing_decode,
                elapsed_wall_time_used=False, remaining_resource_claim=False))
    return prefixes, dict(schema)


def pair_description(predictions, original_mixed_tasks):
    fields = ['progress_probability', 'first_step_probability', 'lexical_probability', 'constant_probability']
    groups = defaultdict(list)
    for row in predictions:
        groups[row['task']].append(row)
    descriptions = []
    for task in original_mixed_tasks:
        available = groups.get(task, [])
        good = [p for p in available if p['historical_reward'] == 1]
        bad = [p for p in available if p['historical_reward'] == 0]
        scores = {}
        if good and bad:
            for field in fields:
                values = [float(a[field] > b[field]) + .5 * float(a[field] == b[field]) for a in good for b in bad]
                scores[field] = float(np.mean(values))
        descriptions.append(dict(task=task, covered_trajectories=len(available), covered_successes=len(good),
            covered_failures=len(bad), success_failure_pairs=len(good)*len(bad),
            pair_auc=scores, no_eligible_pair_means_missing=True))
    macro = {}
    mixed = [r for r in descriptions if r['pair_auc']]
    for field in fields:
        values = np.array([r['pair_auc'][field] for r in mixed])
        if not len(values):
            macro[field] = dict(tasks=0)
            continue
        rng = np.random.default_rng(2026101902)
        bootstrap = [float(np.mean(rng.choice(values, size=len(values), replace=True))) for _ in range(2000)]
        macro[field] = dict(tasks=len(values), task_macro_pair_auc=float(values.mean()),
            task_bootstrap_95pct=np.quantile(bootstrap, [.025, .975]).tolist())
    return dict(original_mixed_tasks=len(original_mixed_tasks), covered_mixed_tasks=len(mixed),
        total_pairs=sum(r['success_failure_pairs'] for r in mixed), tasks=descriptions, macro=macro,
        interpretation='Task-held-out historical trajectory comparisons, not same-prefix causal action ranking. Eligibility induces survival/long-trajectory selection; absent cutpoints are missing, never failures.')


def main():
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer, AutoModel
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss
    from sklearn.preprocessing import StandardScaler

    if os.environ.get('CUDA_VISIBLE_DEVICES') != '1':
        raise RuntimeError('Use GPU1; GPU0 already hosts the RRM.')
    audit = json.loads(AUDIT.read_text()); early = json.loads(EARLY.read_text())
    pid = early['dataset']['historical_prior_id']
    rows = [r for r in audit['rows'] if r['historical_prior_id'] == pid]
    assert len(rows) == 153 and len({r['task'] for r in rows}) == 49
    row_to_original_index = {r['record_id']:i for i,r in enumerate(rows)}
    initial_embeddings = np.load(EARLY_CACHE)[:, 0]
    early_predictions = {p['record_id']:p for p in early['predictions']}
    mixed_tasks = [r['task'] for r in early['within_task_ranking']['tasks']]
    report = dict(started_at=datetime.now(timezone.utc).isoformat(), phase='constructing_fixed_public_prefixes',
        pid=os.getpid(), actor_changed=False, queue_changed=False, original_audit_changed=False,
        offline_only=True, model_parameters_frozen=True, learned_head_exported=False,
        current_Q0_claim=False, no_hidden_verifier_inputs=True,
        historical_prior_id=pid, original_trajectories=153, original_tasks=49,
        cutpoints=CUTPOINTS, prefix_rule=dict(
            boundary='After the kth complete submitted-command batch and its actual returned public observation.',
            counted_batch='At least one nonempty keystrokes tool call, with a nonempty actual observation. A multi-command batch counts once because observations are merged without reliable per-command IDs.',
            polls='Empty/poll batches do not advance k; their past public observations remain eligible context.',
            future='Only commands and observations already recorded at or before the boundary. No agent analysis/message, terminal flags, verifier text, future steps or final answer.',
            missing='No extrapolation or future padding. A trajectory with fewer than k batches is absent from that cutpoint, not failed.',
            truncation='Initial text uses the identical cached first 12000 characters/4096 tokens. Public interleaved command/observation history retains its last 12000 characters, then tokenizer right-truncates at 4096 tokens.',
            total_text_budget='24000 characters maximum across initial task and public history; 8192 tokens maximum across two independently pooled segments.',
            resource='Only recorded completion usage and observed batch/call counts are features. No configured timeout is interpreted as elapsed or remaining time.'),
        representation=dict(model=str(MODEL), GPU=1, frozen=True, dtype='bfloat16', attention='sdpa',
            left_padding=True, last_token_pooling=True, per_segment_L2_normalization=True,
            instruction=None, dimensions=2560, embedding_cache=str(CACHE),
            initial_segment_reused_from=str(EARLY_CACHE), batch_size=4),
        fixed_classifier='LogisticRegression C=1, max_iter=1000, random_state=1901; no hyperparameter search.',
        numeric_feature_names=['submitted_tool_calls_so_far','submitted_command_characters_so_far',
            'public_observation_characters_so_far','recorded_completion_tokens_so_far',
            'error_mentions_in_retained_history','traceback_mentions_in_retained_history',
            'not_found_mentions_in_retained_history','failed_mentions_in_retained_history',
            'completed_nonempty_command_batches','steps_missing_completion_usage'],
        folds='Original five task-grouped folds, retained at every cutpoint.',
        selection_warning='Fixed cutpoint eligibility does not inspect reward/terminal flags but conditions on trajectory length. This is a survival-selected historical population, changing across cutpoints.',
        design_limit='Two segments and cumulative numeric resources differ from the first-step three-segment diagnostic. Comparisons against cached first-step predictions describe the same covered records, not an isolated causal effect of extra history.',
        results={})
    save(report)
    prefixes, schema = public_prefixes(rows)
    report['schema_audit'] = schema
    report['coverage'] = [dict(cutpoint=k, covered_trajectories=sum(p['cutpoint']==k for p in prefixes),
        covered_tasks=len({p['task'] for p in prefixes if p['cutpoint']==k}),
        missing_trajectories=sum(not any(p['record_id']==r['record_id'] and p['cutpoint']==k for p in prefixes) for r in rows)) for k in CUTPOINTS]
    report['prefix_cache_index'] = [{key:value for key,value in p.items() if key not in ['history_tail','numeric']} for p in prefixes]
    report['phase'] = 'loading_frozen_model'; save(report)
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL), local_files_only=True, padding_side='left', truncation_side='right')
    load_start = time.perf_counter()
    model = AutoModel.from_pretrained(str(MODEL), local_files_only=True,
        torch_dtype=torch.bfloat16, attn_implementation='sdpa').to('cuda:0').eval()
    model.requires_grad_(False)
    report['load_sec'] = time.perf_counter()-load_start
    report['phase'] = 'embedding_progress_prefixes'; report['embedded_histories']=0; save(report)
    histories = [p['history_tail'] for p in prefixes]
    token_lengths = [len(t) for t in tokenizer(histories, padding=False, truncation=False)['input_ids']]
    report['token_statistics'] = dict(histories=len(histories), token_cap=4096,
        truncated_histories=sum(n>4096 for n in token_lengths),
        raw_token_quantiles=np.quantile(token_lengths,[0,.5,.9,1]).tolist(),
        by_cutpoint=[dict(cutpoint=k, histories=sum(p['cutpoint']==k for p in prefixes),
            truncated_histories=sum(n>4096 for p,n in zip(prefixes,token_lengths) if p['cutpoint']==k)) for k in CUTPOINTS])
    features = np.empty((len(prefixes),2,2560),dtype=np.float32)
    for i,p in enumerate(prefixes):
        features[i,0] = initial_embeddings[row_to_original_index[p['record_id']]]
    start=time.perf_counter()
    for offset in range(0,len(histories),4):
        batch=tokenizer(histories[offset:offset+4],padding=True,truncation=True,max_length=4096,return_tensors='pt').to('cuda:0')
        with torch.inference_mode():
            out=model(**batch,use_cache=False)
            assert torch.all(batch['attention_mask'][:,-1]==1)
            embedded=F.normalize(out.last_hidden_state[:,-1].float(),p=2,dim=1).cpu().numpy()
        assert np.isfinite(embedded).all()
        features[offset:offset+len(embedded),1]=embedded
        report['embedded_histories']=offset+len(embedded); report['embedding_elapsed_sec']=time.perf_counter()-start
        save(report)
        if offset==0:
            print(json.dumps(dict(phase='first_progress_embedding_verified',shape=list(embedded.shape),coverage=report['coverage'])),flush=True)
        del out,batch,embedded
    np.save(CACHE,features)
    report['peak_gpu_memory_gib']=torch.cuda.max_memory_allocated()/1024**3
    report['embedding_cache_shape']=list(features.shape)
    del model;torch.cuda.empty_cache()
    report['phase']='crossfitting_fixed_cutpoints';save(report)
    def metrics(y,p):
        return dict(auc=float(roc_auc_score(y,p)) if len(set(y))>1 else None,
            brier=float(brier_score_loss(y,p)),logloss=float(log_loss(y,np.clip(p,1e-6,1-1e-6),labels=[0,1])))
    for k in CUTPOINTS:
        indices=[i for i,p in enumerate(prefixes) if p['cutpoint']==k]
        current=[prefixes[i] for i in indices]
        x=features[indices].reshape(len(indices),-1)
        num=np.log1p(np.array([p['numeric'] for p in current],dtype=np.float64))
        y=np.array([p['historical_reward'] for p in current],dtype=int)
        fold=np.array([p['fold'] for p in current])
        predicted=np.zeros(len(current));constant=np.zeros(len(current));fold_results=[]
        for f in sorted(set(fold)):
            train=fold!=f;test=fold==f;rate=float(y[train].mean());constant[test]=rate
            if len(set(y[train]))<2:
                predicted[test]=rate;fold_results.append(dict(fold=int(f),trained=False,train=int(train.sum()),test=int(test.sum())))
                continue
            scaler=StandardScaler().fit(num[train]);head=LogisticRegression(C=1,max_iter=1000,random_state=1901)
            head.fit(np.concatenate([x[train],scaler.transform(num[train])],axis=1),y[train])
            predicted[test]=head.predict_proba(np.concatenate([x[test],scaler.transform(num[test])],axis=1))[:,1]
            fold_results.append(dict(fold=int(f),trained=True,train=int(train.sum()),test=int(test.sum()),solver_iterations=head.n_iter_.tolist()))
        first=np.array([early_predictions[p['record_id']]['semantic_probability'] for p in current])
        lexical=np.array([early_predictions[p['record_id']]['lexical_probability'] for p in current])
        preds=[dict(record_id=p['record_id'],task=p['task'],fold=p['fold'],historical_reward=int(label),
            progress_probability=float(a),first_step_probability=float(b),lexical_probability=float(c),constant_probability=float(d))
            for p,label,a,b,c,d in zip(current,y,predicted,first,lexical,constant)]
        grouped=defaultdict(list)
        for i,p in enumerate(current):grouped[p['task']].append(i)
        def difference(baseline):
            delta=np.array([float(np.mean((predicted[ids]-y[ids])**2-(baseline[ids]-y[ids])**2)) for ids in grouped.values()])
            rng=np.random.default_rng(2026101901);boot=[float(np.mean(rng.choice(delta,size=len(delta),replace=True))) for _ in range(2000)]
            return dict(task_mean_brier_delta=float(delta.mean()),task_bootstrap_95pct=np.quantile(boot,[.025,.975]).tolist(),
                meaning='Task-clustered historical uncertainty; not a pointwise value-error bound.')
        result=dict(covered_trajectories=len(current),covered_tasks=len(grouped),
            successes=int(y.sum()),failures=int((1-y).sum()),progress=metrics(y,predicted),
            first_step_on_covered_records=metrics(y,first),lexical_on_covered_records=metrics(y,lexical),
            train_fold_constant=metrics(y,constant),progress_minus_constant=difference(constant),
            progress_minus_cached_first_step=difference(first),fold_results=fold_results,
            predictions=preds,within_task_pairs=pair_description(preds,mixed_tasks))
        report['results'][str(k)]=result;save(report)
        print(json.dumps(dict(cutpoint=k,coverage=len(current),tasks=len(grouped),progress=result['progress'],
            constant=result['train_fold_constant'],pair_macro=result['within_task_pairs']['macro'])),flush=True)
    report['phase']='finished';save(report)
    print(json.dumps(dict(report=str(OUTPUT),phase='finished',embedding_sec=report['embedding_elapsed_sec'])),flush=True)


if __name__=='__main__':main()
