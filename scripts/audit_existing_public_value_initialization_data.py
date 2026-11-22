"""Local-only corpus inventory for off-policy state-value initialization.

Projected metadata reads and bounded public-message samples, no downloads,
actor calls, fitting, full trajectory relabeling or heldout source access.
"""
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path('/cpfs01/pnx/power_agent')
DATA = ROOT / 'data/terminal_training_trajectories_20261005'
OUT = ROOT / 'artifacts/existing_public_value_initialization_data_round26_20261012.json'


def public_sample(file, schema):
    column = 'conversations' if 'conversations' in schema.names else 'messages'
    # First 32 rows only: proof of observable transcript representation, not a
    # population count of all legal prefixes or verification of author outcomes.
    rows = next(file.iter_batches(batch_size=32, columns=[column])).to_pylist()
    terminal_feedback_rows = tool_feedback_rows = action_then_feedback_rows = 0
    role_counts = Counter()
    for row in rows:
        messages = row[column] or []
        if isinstance(messages, str):
            messages = json.loads(messages)
        have_action = False
        terminal_feedback = tool_feedback = action_feedback = False
        for m in messages:
            role = m.get('role')
            role_counts[str(role)] += 1
            text = m.get('content') or ''
            if not isinstance(text, str):
                text = json.dumps(text)
            if role == 'assistant':
                have_action = True
            elif have_action and role in ['user', 'tool']:
                marked = any(x in text for x in ['New Terminal Output:', 'Current Terminal Screen:', 'Current terminal state:'])
                terminal_feedback |= marked
                tool_feedback |= role == 'tool'
                action_feedback |= marked or role == 'tool'
        terminal_feedback_rows += terminal_feedback
        tool_feedback_rows += tool_feedback
        action_then_feedback_rows += action_feedback
    return dict(sample_rule='Alphabetic file order, first 32 rows per file, no outcome-based choice',
                sampled_rows=len(rows), role_counts=dict(role_counts),
                terminal_feedback_rows=terminal_feedback_rows,
                tool_role_feedback_rows=tool_feedback_rows,
                action_then_observed_feedback_rows=action_then_feedback_rows,
                actual_process_or_filesystem_checkpoint_present=False,
                caveat='Message-level public observations are available. Each future prefix must stop before future outputs and official verifier observations; this sample is not a hidden-content audit or proof of full physical state.')


def main():
    files = []
    for path in sorted(DATA.rglob('*.parquet')):
        f = pq.ParquetFile(path)
        schema = f.schema_arrow
        rec = dict(file=str(path), rows=f.metadata.num_rows,
                   columns=schema.names, flattened_leaf_fields=f.schema.names,
                   explicit_reward_or_success_column=any(k in f.schema.names for k in ['reward', 'rewards', 'success', 'passed']),
                   logged_behavior_token_logprobs=any('logprob' in k for k in f.schema.names),
                   sampled_public_state=public_sample(f, schema))
        if 'metadata' in schema.names:
            rows = f.read(columns=['metadata']).to_pylist()
            metadata = [x['metadata'] for x in rows]
            rec.update(unique_task_names=len({m['task'] for m in metadata}),
                       unique_trial_names=len({m['trial_name'] for m in metadata}),
                       source_models=dict(Counter(m['source_model'] for m in metadata)),
                       metadata_fields=list(metadata[0]))
        else:
            columns = [k for k in ['task', 'query', 'model', 'agent', 'result', 'trial_name', 'trace_source'] if k in schema.names]
            rows = f.read(columns=columns).to_pylist()
            for name in ['task', 'query', 'trial_name']:
                if name in columns:
                    rec['unique_' + name] = len({x[name] for x in rows})
            for name in ['model', 'agent', 'result', 'trace_source']:
                if name in columns:
                    rec[name + '_counts'] = dict(Counter('null' if x[name] is None else str(x[name]) for x in rows))
            if 'trace_source' in columns:
                main = [x for x in rows if x['trace_source'] == 'main']
                rec.update(main_rows=len(main), main_unique_tasks=len({x['task'] for x in main}),
                           main_unique_trials=len({x['trial_name'] for x in main}))
        files.append(rec)
    tmax = json.loads((ROOT / 'artifacts/tmax_training_value_label_audit_20261011.json').read_text())
    historical = json.loads((ROOT / 'artifacts/onpolicy_value_training_audit_20261011.json').read_text())
    cards = {
        'TerminalTraj': 'https://arxiv.org/html/2602.01244v1',
        'Nemotron': 'https://arxiv.org/html/2602.21193v1',
        'OpenThoughts': 'https://huggingface.co/datasets/open-thoughts/OpenThoughts-Agent-SFT-100K',
        'TMax': 'https://huggingface.co/datasets/allenai/tmax-sft',
    }
    interpretations = [
        dict(dataset='TMax SFT', local_all=10726, author_success_members=5795,
             non_success_members_unknown=4931, deduplicated_trials=10726,
             label='5795 author-selected positives, not locally reverified. The rest remain unknown.',
             source=cards['TMax'], prior='Qwen3.6-27B teacher, not current 35B guide prior',
             possible_use='Positive/off-policy semantic or progress representation initialization; need genuine negative outcomes for calibrated scalar probability.',
             invalid_use='Treating not-in-success as R0 or teacher positive prefix as current-policy Q=1.'),
        dict(dataset='TerminalTraj', local_rows=20000,
             label='Paper reports execution-verified generated trajectories; local release has query/messages only, no per-row raw verifier evidence or negative outcome field.',
             source=cards['TerminalTraj'], prior='Paper uses Qwen3-Coder-480B / Terminus-2; local schema omits model profile.',
             possible_use='Author-verified positive demonstrations / action-observation representation.',
             invalid_use='Claiming local row-level R validation or negative contrasts; automatically assigning early-prefix value1.'),
        dict(dataset='Nemotron Terminal Corpus', local_rows=sum(x['rows'] for x in files if 'nvidia__' in x['file']),
             label='No explicit per-row reward. Paper permits unsuccessful/incomplete traces and reports unfiltered synthetic training better than success-only; data_filtered filename is not a success label.',
             source=cards['Nemotron'], prior='Local metadata records teacher model; paper uses DeepSeek-V3.2 / Terminus-2.',
             possible_use='Large public actual action/feedback corpus; initialize representations or bounded public error/recovery auxiliary targets, not success probability without outcome join.',
             invalid_use='Treating all retained rows as positive or noncompletion as genuine official R0.'),
        dict(dataset='OpenThoughts-Agent-SFT-100K', local_rows=9434,
             label='result is rollout bookkeeping: null5942, AgentTimeoutError3482, DaytonaError6, DaytonaNotFoundError4. No raw success scores. Summarization fragments are not new trials.',
             source=cards['OpenThoughts'], prior='GLM teacher / Terminus-2 / Daytona, not current Qwen prior.',
             possible_use='Off-policy public feedback and error/recovery representations; model timeout can separately label an observed timeout event under that historical contract.',
             invalid_use='null=success, timeout=officialwrong, or counting summaries as independently labeled trajectories.'),
    ]
    report = dict(at=datetime.now(timezone.utc).isoformat(), scan_root=str(DATA),
        files=files, file_count=len(files), corpus_interpretation=interpretations,
        catalog_only_not_downloaded=[dict(dataset='OpenThoughts-Agent-v1-SFT',
            local_card=str(DATA / 'open-thoughts__OpenThoughts-Agent-v1-SFT/README.md'),
            local_parquet_rows=0, card_reported_traces=15200,
            note='Local card describes GLM4.6-AWQ/Terminus-2 SFT traces and a separate approximately720-task RL environment dataset. Neither is an already-local outcome-labeled trajectory pool.')],
        actor_calls=0, encoder_calls=0, model_fit=False, downloads=0,
        heldout_read=False, explicit_binary_outcome_positives_negatives_both_available=False,
        existing_TMax_membership_audit=str(ROOT / 'artifacts/tmax_training_value_label_audit_20261011.json'),
        TMax_success_subset_missing_not_failure=tmax['all_trial_names_not_in_success'],
        historical_private_audit_summary=historical['summary'],
        historical_warning='Historical TB labels include benchmark tasks; largest internally consistent prior cohort153 trials/49 tasks/8 mixed tasks is not an independent external training pool. Must freeze benchmark task-group split rather than fit and report all89 heldout.',
        usable_auxiliary_targets=[
            'Observable missing program/file/permission or checkout error cues at a public execution boundary, with explicitly limited semantics.',
            'Public self-test command and actual test output as a separate local-test target only when its identity and results are recorded; not official hidden reward.',
            'Future recovery from a public error as off-policy behavior-dependent sequence supervision; success rollout may include bad intermediate states.',
        ],
        next_steps=[
            'First seek original trial outcome manifests/reward files keyed by exact trial_name+run_id for already-downloaded TMax all10726 or Nemotron skill-based traces. Metadata-only join before any new corpus download; require explicit success and failure plus verifier validity.',
            'If author raw outcomes are unavailable, request/verifiably collect a fixed independent external task cohort with multi-rollout outcomes under the intended current guide/resource profile; group splits before collection.',
            'A representation initialized on public action/observation and observable error/recovery can be useful despite off-policy mismatch, but must be calibrated using genuine current-policy labels and evaluated on unopened task groups.',
            'Resource fields, policy logprobs, actual snapshots and controller state are missing in public exports: importance weighting cannot reconstruct exact current-guide Q from these files alone.',
        ],
        on_off_policy='Teacher E[R|public h] identifies a historical behavior/resource/selection-conditioned value, not current guide continuation Q. Public transcript may omit hidden filesystem/process state; selection-on-success further biases the conditional distribution. Lack of behavior logprobs prevents justified trajectory importance ratios.',
    )
    OUT.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps(dict(output=str(OUT), files=len(files), local_rows_by_corpus={x['dataset']:x.get('local_rows',x.get('local_all')) for x in interpretations})))


if __name__ == '__main__':
    main()
