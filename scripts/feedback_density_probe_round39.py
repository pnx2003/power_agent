"""Opus-led feedback response contrast: prepare, score two frozen teachers, summarize."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time

ROOT = Path('/cpfs01/pnx/power_agent')
DIRECTORY = ROOT / 'artifacts/feedback_density_probe_round39_20261012'
MANIFEST = DIRECTORY / 'manifest.json'


def stamp():
    return datetime.now(timezone.utc).isoformat()


def save(path, data):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def prepare():
    from tokenizers import Tokenizer
    if DIRECTORY.exists():
        raise RuntimeError('Preserve the original registered probe')
    DIRECTORY.mkdir()
    old = json.loads((ROOT / 'artifacts/rl_published_pair_token_diagnostic_RL500_serialization_refill1_round32_20261012/manifest.json').read_text())
    tokenizer_path = ROOT / 'artifacts/RL500_same_context_metadata_preparation_round32_20261012/rl500_tokenizer.json'
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    audit = json.loads((ROOT / 'artifacts/onpolicy_value_training_audit_20261011.json').read_text())
    prior = {r['record_id']:r for r in audit['rows'] if r['historical_prior_id'] == 6}
    eligible = json.loads((ROOT / 'artifacts/historical_progress_value_20261011.json').read_text())['results']['4']['predictions']
    groups = defaultdict(list)
    for row in eligible:
        groups[row['task']].append(row)
    groups = {k:sorted(v, key=lambda r:r['record_id']) for k,v in groups.items()
        if {r['historical_reward'] for r in v} == {0, 1}}
    # Registration fixes target, masking and statistics before any teacher scores.
    registration = dict(at=stamp(), proposal_source='claude_opus_lead_idea_round39_20261012.json',
        primary='D_command_mean = (RL-start logp with actual feedback) - (RL-start logp with fixed placeholder), averaged over command tokens.',
        contrasts=['Ordinary RL-start command-token ratio', 'Same-task rotated feedback contrast', 'Global versus task-macro rank'],
        task_selection='All previously covered mixed-outcome task groups at fixed fourth actual command batch; outcome-stratified descriptive diagnostic, no new holdout.',
        groups={k:[r['record_id'] for r in v] for k,v in groups.items()},
        caps=dict(task=2048, prior_command=128, prior_feedback=512, target_message=128, target_command=128),
        swap='Next record ID cyclically within the same task; never choose swap by its reward.',
        placeholder='[OUTPUT WITHHELD]', target_position='Fourth completed nonempty command batch, scored before its feedback.',
        renderer='Fixed diagnostic ChatML task + three earlier command/observation exchanges; target reasoning note and actual command batch in separate fixed token spans.',
        scope='Canonical diagnostic re-encoding, not recovered historical behavior densities or identical-state counterfactuals. No fourth feedback, future steps, final outcome or verifier text in inputs.',
        models=old['models'], required_model_readiness_report=old['required_model_readiness_report'],
        tokenizer_path=str(tokenizer_path),
        inference_dtype='BF16 language body and head, full-vocabulary float32 log normalization',
        fitting=0, actor_API_VM_calls=0)
    save(DIRECTORY / 'registration.json', registration)

    def clip(text, cap, tail=False):
        ids = tokenizer.encode(text).ids
        return tokenizer.decode(ids[-cap:] if tail else ids[:cap], skip_special_tokens=False)

    cases = {}
    labels = []
    for task, rows in sorted(groups.items()):
        for selected in rows:
            record = prior[selected['record_id']]
            document = json.loads(Path(record['trajectory']).read_text())
            initial = next(s['message'] for s in document['steps'] if s.get('source') == 'user')
            task_text = initial.split('Task Description:', 1)[-1].split('Current terminal state:', 1)[0].strip()
            public = []
            for step in document['steps']:
                if step.get('source') != 'agent':
                    continue
                commands = '\n'.join(str(c.get('arguments', {}).get('keystrokes', '')) for c in step.get('tool_calls', []))
                observation = '\n'.join(str(r.get('content', '')) for r in (step.get('observation') or {}).get('results', []))
                if not commands.strip() or not observation.strip():
                    continue
                public.append(dict(commands=commands, observation=observation, message=step.get('message') or ''))
                if len(public) == 4:
                    break
            assert len(public) == 4
            target_note = tokenizer.encode(public[3]['message']).ids[:128]
            target_command = tokenizer.encode(public[3]['commands']).ids[:128]
            header = tokenizer.encode('[Reasoning note]\n').ids
            separator = tokenizer.encode('\n[Next command batch]\n').ids
            target = header + target_note + separator + target_command
            command_start = len(header) + len(target_note) + len(separator)
            assert target_command
            cases[record['record_id']] = dict(record_id=record['record_id'], task=task,
                task_text=clip(task_text, 2048), history=public[:3], target_ids=target,
                command_start=command_start, command_count=len(target_command))
            labels.append(dict(record_id=record['record_id'], task=task, historical_reward=record['historical_reward']))
    packets = []
    for task, rows in sorted(groups.items()):
        for index, selected in enumerate(rows):
            case = cases[selected['record_id']]
            partner = cases[rows[(index + 1) % len(rows)]['record_id']]
            for condition in ('actual', 'neutral', 'swapped'):
                messages = [('system', 'You are a terminal agent. Given a task and observed shell interactions, write a reasoning note and the next shell command batch.'), ('user', case['task_text'])]
                for turn_index, turn in enumerate(case['history']):
                    messages.append(('assistant', 'Executed command batch:\n' + clip(turn['commands'], 128)))
                    output = turn['observation'] if condition == 'actual' else (
                        '[OUTPUT WITHHELD]' if condition == 'neutral' else partner['history'][turn_index]['observation'])
                    messages.append(('user', 'Observed terminal output:\n' + clip(output, 512, tail=True)))
                context = ''.join('<|im_start|>' + role + '\n' + content + '<|im_end|>\n' for role,content in messages)
                context += '<|im_start|>assistant\n'
                prefix = tokenizer.encode(context).ids
                target = case['target_ids']
                packets.append(dict(record_id=case['record_id'], task=task, condition=condition,
                    swapped_from_record=partner['record_id'] if condition == 'swapped' else None,
                    input_ids=prefix + target, target_positions=list(range(len(prefix), len(prefix) + len(target))),
                    command_positions=list(range(len(prefix) + case['command_start'], len(prefix) + len(target))),
                    context_tokens=len(prefix), target_tokens=len(target), command_tokens=case['command_count']))
    for record_id in cases:
        corresponding = [p for p in packets if p['record_id'] == record_id]
        assert len(corresponding) == 3
        assert all([p['input_ids'][i] for i in p['target_positions']] == cases[record_id]['target_ids'] for p in corresponding)
    inputs = DIRECTORY / 'public_packets.jsonl'
    inputs.write_text(''.join(json.dumps(p) + '\n' for p in packets))
    save(DIRECTORY / 'outcome_labels.json', labels)
    manifest = dict(registration, public_inputs=str(inputs), labels=str(DIRECTORY / 'outcome_labels.json'),
        record_count=len(cases), task_count=len(groups), packets=len(packets),
        context_token_sum=sum(p['context_tokens'] for p in packets), target_token_sum=sum(p['target_tokens'] for p in packets),
        target_IDs_identical_across_conditions=True)
    save(MANIFEST, manifest)
    print(json.dumps({k:manifest[k] for k in ('record_count', 'task_count', 'packets', 'context_token_sum', 'target_token_sum')}))


def score_role(role):
    from scripts.run_same_context_token_density_round32 import readiness
    from scripts.same_context_token_density_core_round32 import torch_selected_logprobs
    manifest = json.loads(MANIFEST.read_text())
    spec = manifest['models'][role]
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == str(spec['physical_GPU'])
    assert readiness(manifest)['ready']
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    status = DIRECTORY / (role + '_status.json')
    if status.exists():
        raise RuntimeError('This role has already been attempted')
    report = dict(at=stamp(), pid=os.getpid(), role=role, phase='loading_checkpoint', completed=0,
        actor_API_VM_calls=0, fitting=0)
    save(status, report)
    try:
        import torch
        from transformers import Qwen3_5ForConditionalGeneration
        started = time.perf_counter()
        model, loading = Qwen3_5ForConditionalGeneration.from_pretrained(spec['path'], local_files_only=True,
            torch_dtype=torch.bfloat16, attn_implementation='sdpa', output_loading_info=True)
        missing = list(loading.get('missing_keys') or [])
        assert all(k.startswith('model.visual.') for k in missing)
        assert not loading.get('unexpected_keys') and not loading.get('mismatched_keys') and not loading.get('error_msgs')
        body = model.model.language_model.to('cuda:0').eval()
        head = model.lm_head.to('cuda:0').eval()
        model.requires_grad_(False)
        report.update(phase='scoring_fixed_public_packets', load_seconds=time.perf_counter() - started,
            language_dtypes=dict(Counter(str(p.dtype) for p in body.parameters())), head_dtype=str(head.weight.dtype))
        save(status, report)
        output = DIRECTORY / (role + '_scores.jsonl')
        with output.open('x') as stream:
            for line in Path(manifest['public_inputs']).open():
                packet = json.loads(line)
                ids = packet['input_ids']
                actual = torch.tensor([ids], device='cuda:0', dtype=torch.long)
                torch.cuda.synchronize()
                start = time.perf_counter()
                with torch.inference_mode():
                    hidden = body(input_ids=actual, attention_mask=torch.ones_like(actual),
                        use_cache=False, return_dict=True).last_hidden_state
                    values, _ = torch_selected_logprobs(hidden, head, ids,
                        packet['target_positions'], [1] * len(ids), chunk=64)
                torch.cuda.synchronize()
                command_values = values[-packet['command_tokens']:]
                row = {k:packet[k] for k in ('record_id', 'task', 'condition', 'context_tokens', 'target_tokens', 'command_tokens')}
                row.update(role=role, target_logp_sum=sum(values), target_logp_mean=sum(values) / len(values),
                    command_logp_sum=sum(command_values), command_logp_mean=sum(command_values) / len(command_values),
                    token_logprobs=values, forward_seconds=time.perf_counter() - start)
                stream.write(json.dumps(row) + '\n')
                stream.flush()
                report.update(completed=report['completed'] + 1, last_forward_seconds=row['forward_seconds'],
                    cuda_peak_bytes=torch.cuda.max_memory_allocated())
                save(status, report)
                del hidden, actual
        report.update(phase='completed_once', finished_at=stamp(), output=str(output))
        save(status, report)
    except BaseException as error:
        report.update(phase='failed', error_type=type(error).__name__, error=str(error))
        save(status, report)
        raise


def summarize():
    import numpy as np
    manifest = json.loads(MANIFEST.read_text())
    scores = {}
    for role in ('published_start', 'RL500'):
        status = json.loads((DIRECTORY / (role + '_status.json')).read_text())
        assert status['phase'] == 'completed_once' and status['completed'] == manifest['packets']
        scores[role] = {(r['record_id'], r['condition']):r for r in
            (json.loads(line) for line in (DIRECTORY / (role + '_scores.jsonl')).open())}
    rows = []
    for label in json.loads(Path(manifest['labels']).read_text()):
        record_id = label['record_id']
        row = dict(label)
        for prefix, metric in (('command', 'command_logp_mean'), ('full', 'target_logp_mean')):
            ratios = {condition:scores['RL500'][record_id, condition][metric] - scores['published_start'][record_id, condition][metric]
                for condition in ('actual', 'neutral', 'swapped')}
            row.update({prefix + '_raw_ratio':ratios['actual'], prefix + '_D':ratios['actual'] - ratios['neutral'],
                prefix + '_swapped_D':ratios['swapped'] - ratios['neutral']})
        row['command_tokens'] = scores['RL500'][record_id, 'actual']['command_tokens']
        rows.append(row)
    fields = ['command_D', 'command_raw_ratio', 'command_swapped_D', 'full_D', 'full_raw_ratio']
    groups = defaultdict(list)
    for row in rows:
        groups[row['task']].append(row)

    def auc(positive, negative, field):
        return float(np.mean([float(a[field] > b[field]) + .5 * float(a[field] == b[field]) for a in positive for b in negative]))

    task_metrics = []
    for task, selected in sorted(groups.items()):
        positive = [r for r in selected if r['historical_reward'] == 1]
        negative = [r for r in selected if r['historical_reward'] == 0]
        task_metrics.append(dict(task=task, cases=len(selected), pairs=len(positive) * len(negative),
            auc={field:auc(positive, negative, field) for field in fields},
            command_D_mean_difference=float(np.mean([r['command_D'] for r in positive]) - np.mean([r['command_D'] for r in negative]))))
    rng = np.random.default_rng(2026103901)
    macro = {}
    for field in fields:
        values = np.array([r['auc'][field] for r in task_metrics])
        macro[field] = dict(task_macro_AUC=float(values.mean()),
            task_bootstrap95=np.quantile(rng.choice(values, size=(20000, len(values))).mean(axis=1), [.025, .975]).tolist())
    contrasts = {}
    for other in ('command_raw_ratio', 'command_swapped_D'):
        differences = np.array([r['auc']['command_D'] - r['auc'][other] for r in task_metrics])
        contrasts['command_D_minus_' + other] = dict(task_macro_difference=float(differences.mean()),
            paired_task_bootstrap95=np.quantile(rng.choice(differences, size=(20000, len(differences))).mean(axis=1), [.025, .975]).tolist())
    differences = np.array([r['command_D_mean_difference'] for r in task_metrics])
    contrasts['command_D_success_minus_failure'] = dict(task_macro_mean_difference=float(differences.mean()),
        task_bootstrap95=np.quantile(rng.choice(differences, size=(20000, len(differences))).mean(axis=1), [.025, .975]).tolist())
    positive = [r for r in rows if r['historical_reward'] == 1]
    negative = [r for r in rows if r['historical_reward'] == 0]
    result = dict(at=stamp(), phase='completed_offline_feedback_contrast', task_count=len(groups), cases=len(rows),
        success_failure_pairs=sum(r['pairs'] for r in task_metrics), primary_field='command_D',
        macro=macro, paired_contrasts=contrasts, global_AUC={f:auc(positive, negative, f) for f in fields},
        tasks=task_metrics, rows=rows, role_compute={role:json.loads((DIRECTORY / (role + '_status.json')).read_text()) for role in scores},
        scalar_nuisance_cancel_scope='Observation-independent candidate/style terms cancel in the contrast; feedback-dependent style and model-context artifacts can remain.',
        source_scope=manifest['scope'], same_state_pairs_available=False, current_actor_value_identified=False,
        actor_API_VM_calls=0, policy_or_critic_fit=0)
    save(DIRECTORY / 'summary.json', result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('tasks', 'rows', 'role_compute')}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=('prepare', 'score', 'summarize'), required=True)
    parser.add_argument('--role', choices=('published_start', 'RL500'))
    args = parser.parse_args()
    if args.mode == 'prepare':
        prepare()
    elif args.mode == 'score':
        score_role(args.role)
    else:
        summarize()
