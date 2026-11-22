"""Frozen Qwen embeddings, task-held-out historical outcome prediction only."""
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
MODEL = Path('/cpfs01/models/Qwen/Qwen3-Embedding-4B')
OUTPUT = ROOT / 'artifacts/historical_semantic_value_20261011.json'
CACHE = ROOT / 'artifacts/historical_semantic_value_20261011.npy'


def save(report):
    report['updated_at'] = datetime.now(timezone.utc).isoformat()
    OUTPUT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')


def within_task_ranking(report, rows):
    """Describe held-out-task predictions; no additional fitting or choices."""
    predictions = {p['record_id']:p for p in report['predictions']}
    groups = defaultdict(list)
    for row in rows:
        groups[row['task']].append(row)
    retained = []
    for task, task_rows in sorted(groups.items()):
        positive = [r for r in task_rows if r['historical_reward'] == 1]
        negative = [r for r in task_rows if r['historical_reward'] == 0]
        if not positive or not negative:
            continue
        scores = {}
        for field in ['semantic_probability', 'lexical_probability', 'constant_probability']:
            wins = []
            for success in positive:
                for failure in negative:
                    a = predictions[success['record_id']][field]
                    b = predictions[failure['record_id']][field]
                    wins.append(float(a > b) + .5 * float(a == b))
            scores[field] = float(np.mean(wins))
        initial = []
        for row in task_rows:
            document = json.loads(Path(row['trajectory']).read_text())
            initial.append(next(s['message'] for s in document['steps'] if s.get('source') == 'user'))
        normalize = lambda text: re.sub(r'root@[A-Za-z0-9_.-]+(?=[:#])', 'root@HOST', text)
        def normalize_initial(text):
            preamble, state = text.split('Current terminal state:', 1)
            return preamble + 'Current terminal state:' + normalize(state)
        descriptions = [text.split('Task Description:', 1)[1].split('Current terminal state:', 1)[0].strip() for text in initial]
        terminal = [text.split('Current terminal state:', 1)[1] for text in initial]
        retained.append(dict(task=task, trajectories=len(task_rows), successes=len(positive), failures=len(negative),
            success_failure_pairs=len(positive)*len(negative), task_fold=task_rows[0]['task_group_fold'],
            held_out_prediction_only=True, pair_auc=scores,
            initial_visible_context=dict(raw_distinct_messages=len(set(initial)),
                hostname_only_normalized_distinct_messages=len({normalize_initial(t) for t in initial}),
                distinct_trimmed_task_descriptions=len(set(descriptions)),
                hostname_only_normalized_distinct_terminal_states=len({normalize(t) for t in terminal}),
                normalization='Replace only root@ ASCII hostnames in the initial terminal-state section; includes container and Alibaba VM hostnames. Task-description comparison trims surrounding whitespace.',
                actual_common_environment_state_verified=False, actual_native_common_prefix_verified=False)))
    macro = {}
    for field in ['semantic_probability', 'lexical_probability', 'constant_probability']:
        values = np.array([r['pair_auc'][field] for r in retained])
        rng = np.random.default_rng(2026101902)
        bootstrap = [float(np.mean(rng.choice(values, size=len(values), replace=True))) for _ in range(2000)]
        macro[field] = dict(task_macro_pair_auc=float(values.mean()),
            task_bootstrap_95pct=np.quantile(bootstrap, [.025, .975]).tolist())
    return dict(tasks_with_both_outcomes=len(retained), total_pairs=sum(r['success_failure_pairs'] for r in retained),
        tie_score=.5, macro=macro, tasks=retained, no_additional_model_fit=True,
        limitation='Each prediction comes from its task-held-out fold. Comparisons are historical same-task trajectories with potentially different visible prefixes, commands, hidden state and Bernoulli outcome noise. They are not causal candidate ranking or current-prior Q0 evidence. Eight task clusters give limited uncertainty resolution.')


def main():
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer, AutoModel
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss
    from sklearn.preprocessing import StandardScaler

    if os.environ.get('CUDA_VISIBLE_DEVICES') != '1':
        raise RuntimeError('Run with CUDA_VISIBLE_DEVICES=1; GPU0 hosts the existing RRM.')
    audit = json.loads(AUDIT.read_text())
    previous = audit['historical_crossfit']
    prior_id = previous['historical_prior_id']
    rows = [r for r in audit['rows'] if r['historical_prior_id'] == prior_id]
    prior_predictions = previous['predictions']
    assert [r['record_id'] for r in rows] == [r['record_id'] for r in prior_predictions]
    assert len(rows) == 153 and len({r['task'] for r in rows}) == 49
    assert not set(audit['evaluation_tasks_preexcluded']).intersection(r['task'] for r in rows)
    index = json.loads((MODEL / 'model.safetensors.index.json').read_text())
    shards = sorted(set(index['weight_map'].values()))
    assert all((MODEL / shard).exists() for shard in shards)
    report = dict(started_at=datetime.now(timezone.utc).isoformat(), phase='preparing_public_prefixes',
        pid=os.getpid(), offline_only=True, current_Q0_claim=False,
        actor_changed=False, queue_changed=False, actor_parameters_updated=False,
        supervised_head_exported=False, labels_exported_online=False,
        dataset=dict(source=str(AUDIT), historical_prior_id=prior_id,
            trajectories=153, independent_tasks=49, successful_trajectories=100,
            unsuccessful_trajectories=53, record_ids=[r['record_id'] for r in rows],
            task_fold_assignments={r['task']:r['task_group_fold'] for r in rows}),
        representation=dict(model=str(MODEL), model_files_complete=True,
            local_model_shards=[dict(file=shard, bytes=(MODEL / shard).stat().st_size) for shard in shards],
            physical_gpu=1, model_weights_frozen=True, local_files_only=True,
            dtype='bfloat16', attention='sdpa', padding='left',
            pooling='Last hidden-state vector at the final non-padding token; left padding makes this the last sequence position.',
            normalize='L2 normalize each full 2560-dimensional segment vector in float32; concatenate all three segments.',
            embedding_cache=str(CACHE), instruction_prefix=None,
            segments=[dict(name='initial_public_task', characters=12000, tokens=4096),
                dict(name='first_executed_commands', characters=6000, tokens=2048),
                dict(name='first_actual_public_observation', characters=12000, tokens=4096)],
            character_truncation='Take the first N characters, exactly matching the original lexical diagnostic segment boundaries.',
            token_truncation='Tokenizer right truncation, after fixed character truncation.',
            batch_size=4, empty_segment='[empty public segment]',
            primary_documentation=str(MODEL / 'README.md'),
            official_source='https://huggingface.co/Qwen/Qwen3-Embedding-4B'),
        experiment=dict(folds='Existing five task-grouped folds; no label reselection or hyperparameter search.',
            classifier='LogisticRegression C=1.0, max_iter=1000, random_state=1901.',
            numeric_features='log1p of original eight numeric features, StandardScaler fit on each train fold only.',
            representation_training=False, statistical_unit='One trajectory, one prediction; bootstrap clusters are tasks.',
            baseline='Same train-fold success-rate constant and the original lexical diagnostic.',
            no_future_trajectory_steps=True, no_verifier_text_in_features=True))
    save(report)
    segments = [[], [], []]; numeric = []
    for row in rows:
        document = json.loads(Path(row['trajectory']).read_text())
        initial = next(s for s in document['steps'] if s.get('source') == 'user')['message']
        first = next(s for s in document['steps'] if s.get('source') == 'agent')
        calls = first.get('tool_calls') or []
        commands = '\n'.join(c.get('arguments', {}).get('keystrokes', '') for c in calls)
        observation = '\n'.join(str(r.get('content', '')) for r in (first.get('observation') or {}).get('results', []))
        for destination, value, cap in zip(segments, [initial, commands, observation], [12000, 6000, 12000]):
            destination.append(value[:cap] or '[empty public segment]')
        lower = observation.lower()
        numeric.append([len(calls), len(commands), len(observation),
            (first.get('metrics') or {}).get('completion_tokens') or 0,
            lower.count('error'), lower.count('traceback'), lower.count('not found'), lower.count('failed')])
    numeric = np.log1p(np.array(numeric, dtype=np.float64))
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL), local_files_only=True,
        padding_side='left', truncation_side='right')
    report['phase'] = 'loading_frozen_model'; save(report)
    load_started = time.perf_counter()
    model = AutoModel.from_pretrained(str(MODEL), local_files_only=True,
        torch_dtype=torch.bfloat16, attn_implementation='sdpa').to('cuda:0').eval()
    model.requires_grad_(False)
    report['model_load_sec'] = time.perf_counter() - load_started
    report['phase'] = 'embedding_public_prefixes'
    report['embedding_segments_completed'] = 0
    report['first_embedding_verified'] = False
    save(report)
    embed_started = time.perf_counter()
    embeddings = np.empty((len(rows), 3, 2560), dtype=np.float32)
    token_statistics = []
    for part, (texts, max_tokens) in enumerate(zip(segments, [4096, 2048, 4096])):
        lengths = [len(ids) for ids in tokenizer(texts, padding=False, truncation=False)['input_ids']]
        token_statistics.append(dict(segment=part, texts=len(texts), max_tokens=max_tokens,
            truncated_texts=sum(length > max_tokens for length in lengths),
            raw_token_quantiles=np.quantile(lengths, [0, .5, .9, 1]).tolist()))
        for offset in range(0, len(texts), 4):
            batch_text = texts[offset:offset+4]
            batch = tokenizer(batch_text, padding=True, truncation=True,
                max_length=max_tokens, return_tensors='pt').to('cuda:0')
            with torch.inference_mode():
                output = model(**batch, use_cache=False)
                # This is the official README's left-padding pooling branch.
                assert torch.all(batch['attention_mask'][:, -1] == 1)
                pooled = output.last_hidden_state[:, -1].float()
                embedded = F.normalize(pooled, p=2, dim=1).cpu().numpy()
            assert embedded.shape == (len(batch_text), 2560) and np.isfinite(embedded).all()
            embeddings[offset:offset+len(batch_text), part] = embedded
            report['embedding_segments_completed'] += len(batch_text)
            report['first_embedding_verified'] = True
            report['latest_embedding_shape'] = list(embedded.shape)
            report['embedding_elapsed_sec'] = time.perf_counter() - embed_started
            save(report)
            if part == 0 and offset == 0:
                print(json.dumps(dict(phase='first_embedding_verified', shape=list(embedded.shape),
                    model_load_sec=report['model_load_sec'], physical_gpu=1)), flush=True)
            del output, pooled, embedded, batch
    np.save(CACHE, embeddings)
    report['embedding_elapsed_sec'] = time.perf_counter() - embed_started
    report['embedding_cache_shape'] = list(embeddings.shape)
    report['token_statistics'] = token_statistics
    report['peak_gpu_memory_gib'] = torch.cuda.max_memory_allocated() / 1024**3
    del model
    torch.cuda.empty_cache()
    report['phase'] = 'task_group_crossfit'; save(report)
    x = embeddings.reshape(len(rows), -1)
    y = np.array([r['historical_reward'] for r in rows], dtype=int)
    folds = np.array([r['task_group_fold'] for r in rows])
    predictions = np.zeros(len(rows)); constants = np.zeros(len(rows)); fold_results = []
    for fold in sorted(set(folds)):
        train = folds != fold; test = folds == fold
        scaler = StandardScaler().fit(numeric[train])
        train_x = np.concatenate([x[train], scaler.transform(numeric[train])], axis=1)
        test_x = np.concatenate([x[test], scaler.transform(numeric[test])], axis=1)
        estimator = LogisticRegression(C=1.0, max_iter=1000, random_state=1901)
        estimator.fit(train_x, y[train])
        predictions[test] = estimator.predict_proba(test_x)[:, 1]
        constants[test] = y[train].mean()
        fold_results.append(dict(fold=int(fold), train=int(train.sum()), test=int(test.sum()),
            solver_iterations=estimator.n_iter_.tolist()))
    lexical = np.array([r['probability'] for r in prior_predictions])
    assert np.allclose(constants, [r['constant'] for r in prior_predictions])
    def metrics(p):
        return dict(auc=float(roc_auc_score(y, p)), brier=float(brier_score_loss(y, p)),
            logloss=float(log_loss(y, np.clip(p, 1e-6, 1-1e-6), labels=[0, 1])))
    task_indices = defaultdict(list)
    for index, row in enumerate(rows):
        task_indices[row['task']].append(index)
    def cluster_brier_delta(baseline):
        delta = np.array([float(np.mean((predictions[idx]-y[idx])**2-(baseline[idx]-y[idx])**2))
            for idx in task_indices.values()])
        rng = np.random.default_rng(2026101901)
        bootstrap = [float(np.mean(rng.choice(delta, size=len(delta), replace=True))) for _ in range(2000)]
        return dict(task_mean_delta=float(delta.mean()), task_bootstrap_95pct=np.quantile(bootstrap, [.025, .975]).tolist(),
            meaning='Historical grouped uncertainty for Brier difference; not a pointwise value-error certificate.')
    report.update(phase='finished', semantic=metrics(predictions), lexical=metrics(lexical),
        train_fold_constant=metrics(constants), semantic_minus_constant=cluster_brier_delta(constants),
        semantic_minus_lexical=cluster_brier_delta(lexical), fold_results=fold_results,
        predictions=[dict(record_id=r['record_id'], task=r['task'], fold=r['task_group_fold'],
            historical_reward=int(label), semantic_probability=float(prob), lexical_probability=float(lex),
            constant_probability=float(base)) for r, label, prob, lex, base in zip(rows, y, predictions, lexical, constants)],
        limitations=['This is supervised historical early-prefix outcome prediction, not current-prior Q0 or counterfactual action-Q.',
            'Task grouping prevents same-task trajectory/prefix leakage but does not establish new unseen benchmark gains.',
            'One finite return per trajectory and declared historical actor identity do not certify unchanged serving weights.',
            'Frozen embedding cache contains features only. No learned classifier or actor parameters are exported.'])
    report['within_task_ranking'] = within_task_ranking(report, rows)
    save(report)
    print(json.dumps(dict(report=str(OUTPUT), phase='finished', semantic=report['semantic'],
        lexical=report['lexical'], constant=report['train_fold_constant'],
        semantic_minus_constant=report['semantic_minus_constant'],
        semantic_minus_lexical=report['semantic_minus_lexical'], embedding_sec=report['embedding_elapsed_sec'])), flush=True)


if __name__ == '__main__':
    main()
