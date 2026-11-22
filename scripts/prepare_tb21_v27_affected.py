"""Freeze the v27 retry manifest from v26 failure evidence, without merging scores."""

import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'jobs/artifact-mcmc-power-v26-full-8gpu-20260912'
BASELINE = Path('/cpfs01/pnx/terminal-bench-2-1/jobs/tb-2-1-qwen-full2')
JOB = 'artifact-mcmc-power-v27-affected-8gpu-20260914'
CONTROLS = {'bn-fit-modify', 'caffe-cifar-10', 'polyglot-c-py', 'crack-7z-hash'}


def reward(result):
    return ((result.get('verifier_result') or {}).get('rewards') or {}).get('reward')


def audit(path):
    reasons = Counter()
    terminal, saved = set(), set()
    proposal_seconds = 0.0
    for line in path.open():
        # Avoid decoding the large token probability arrays in ordinary samples.
        if '"event": "sample"' in line and '"terminal": true' not in line:
            continue
        event = json.loads(line)
        kind = event['event']
        if kind == 'sample' and event.get('terminal'):
            terminal.add(event['sample_id'])
        elif kind == 'checkpoint_saved':
            saved.add(event['sample_id'])
        elif kind == 'sampling_interrupted':
            reason = event['reason']
            reasons['budget_interruption' if reason in {'TimeoutError', 'SamplingBudgetExhausted'}
                    else 'internal_' + reason] += 1
        elif kind == 'interrupted_extension_rollback':
            reasons['interrupted_action_rollback'] += 1
        elif kind == 'proposal':
            if event['cut_point'] not in event.get('proposed_cut_points', []):
                reasons['reverse_cut_support_missing'] += 1
            seconds = event.get('proposal_wall_seconds', 0)
            proposal_seconds += seconds
            if seconds > 600:
                reasons['proposal_exceeded_ten_minutes'] += 1
    if len(terminal & saved) > 1:
        reasons['multiple_completed_candidates_without_final_selector'] = len(terminal & saved)
    if proposal_seconds > 13800 * 0.4:
        reasons['proposal_budget_over_forty_percent'] += 1
    return dict(reasons)


def main():
    baseline = {path.parent.name.split('__')[0]: reward(json.loads(path.read_text()))
                for path in BASELINE.glob('*/result.json')}
    rows = []
    for path in sorted(SOURCE.glob('*/result.json')):
        name = path.parent.name.split('__')[0]
        result = json.loads(path.read_text())
        previous_reward = reward(result)
        if previous_reward == 1:
            if name in CONTROLS:
                rows.append(dict(task=name, role='regression_control', source_reward=1,
                                 full2_reward=baseline.get(name), reasons={'success_control': 1},
                                 source_trial=str(path.parent)))
            continue
        event_path = path.parent / 'agent/cumulative_mcmc_events.jsonl'
        reasons = audit(event_path) if event_path.exists() else {}
        if baseline.get(name) == 1:
            reasons['full2_success_regression'] = 1
        if reasons:
            rows.append(dict(task=name, role='affected_retry', source_reward=previous_reward,
                             full2_reward=baseline.get(name), reasons=reasons,
                             source_trial=str(path.parent)))
    config = json.loads((ROOT / 'configs/artifact_mcmc_v26_full_8gpu.json').read_text())
    config['job_name'] = JOB
    kwargs = config['agents'][0]['kwargs']
    kwargs.update(recent_cut_probability=0.9, recent_cut_limit=4,
                  completed_candidate_limit=8, final_candidate_selection=True,
                  selector_timeout_sec=90, proposal_timeout_sec=600,
                  proposal_budget_fraction=0.4, incumbent_generation_attempts=6,
                  preserve_live_on_action_error=True)
    config['datasets'][0]['task_names'] = [row['task'] for row in rows]
    manifest = dict(job_name=JOB, created_at=datetime.now(timezone.utc).isoformat(),
                    implementation_version='2026.09.14.1', source_job=str(SOURCE),
                    baseline=str(BASELINE), task_count=len(rows),
                    affected_count=sum(row['role'] == 'affected_retry' for row in rows),
                    control_count=sum(row['role'] == 'regression_control' for row in rows),
                    selection_rule='Non-success v26 tasks with recorded implementation, budget, '
                                   'or final-selection exposure, plus all full2 success regressions '
                                   'and four previously successful controls. Exposure is not proof '
                                   'that the fix will make a task pass.', tasks=rows)
    for name, data in [('configs/artifact_mcmc_v27_affected_8gpu.json', config),
                       ('configs/artifact_mcmc_v27_affected_manifest.json', manifest)]:
        path = ROOT / name
        with path.open('x') as stream:
            json.dump(data, stream, indent=2)
            stream.write('\n')
    print(json.dumps({key: manifest[key] for key in ['job_name', 'task_count', 'affected_count', 'control_count']}))


if __name__ == '__main__':
    main()
