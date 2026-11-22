"""Frozen, label-free public stagnation features on the existing 153 trajectories."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import re

import numpy as np

ROOT = Path('/cpfs01/pnx/power_agent')
REGISTRATION = ROOT / 'artifacts/stagnation_signal_registration_round38_20261012.json'
OUTPUT = ROOT / 'artifacts/stagnation_signal_actual_readback_round38_20261012.json'
ERROR = re.compile(r'(?m)(?:^\s*(?:Traceback \(most recent call last\)|(?:ModuleNotFound|Import|Syntax|Value|Type|Runtime)Error:|fatal:|E\s+AssertionError:|FAILED\s+\S)|^[^\n]{0,160}(?:command not found|No such file or directory|Permission denied))')
ANSI = re.compile(r'\x1b\[[0-?]*[ -/]*[@-~]')
POLL = re.compile(r'^(?:sleep\b|ps\b|jobs\b|tail\b|tmux\s+capture-pane\b)')


def normalize(text):
    return re.sub(r'root@[A-Za-z0-9_.-]+(?=[:#])', 'root@HOST', ANSI.sub('', text)).strip()


def score(window):
    errors = [bool(ERROR.search(r['output'])) for r in window]
    signatures = [(normalize(r['command']), normalize(r['output'])) for r in window]
    repeats = max(Counter(signatures).values())
    repeat_fraction = (repeats - 1) / (len(window) - 1) if len(window) > 1 else 0.
    failure_fraction = sum(errors) / len(window)
    pass_counts = []
    for row in window:
        counts = re.findall(r'\b(\d+) passed\b', row['output'])
        if counts:
            pass_counts.append(int(counts[-1]))
    test_stagnation = float(pass_counts[-1] <= pass_counts[0]) if len(pass_counts) >= 2 else None
    components = [failure_fraction, repeat_fraction]
    if test_stagnation is not None:
        components.append(test_stagnation)
    return dict(score=float(np.mean(components)), failure_fraction=failure_fraction,
        identical_command_and_observation_repeat_fraction=repeat_fraction,
        public_test_stagnation=test_stagnation, test_summary_observations=len(pass_counts))


def auc(positive, negative):
    if not positive or not negative:
        return None
    return float(np.mean([float(a > b) + .5 * float(a == b) for a in positive for b in negative]))


def main():
    if OUTPUT.exists():
        raise RuntimeError('Preserve the original one-shot detector readout')
    registration = dict(at=datetime.now(timezone.utc).isoformat(),
        phase='registered_before_new_detector_readout', historical_prior_id=6,
        primary_public_batch_boundary=8, window_size=5, alarm_threshold=.6,
        command_counting='Nonempty commands plus actual public observation; empty/pure poll batches excluded.',
        components=['Five-batch observed explicit-error fraction',
            'Repeated identical command AND normalized observation fraction',
            'No increase across at least two actual public pytest passed-count summaries, otherwise missing'],
        aggregation='Equal average of available components; no fitting or threshold/weight search.',
        normalization='Strip ANSI and replace only root@ ASCII hostnames; preserve substantive outputs.',
        prefix_inputs_exclude=['Future steps', 'Final message', 'Verifier output', 'Terminal success flags', 'Reward'],
        interpretation='Retrospective development test of this concrete detector, not proof of restart benefit or impossibility of other detectors.',
        model_API_GPU_VM_calls=0)
    REGISTRATION.write_text(json.dumps(registration, indent=2) + '\n')
    audit = json.loads((ROOT / 'artifacts/onpolicy_value_training_audit_20261011.json').read_text())
    cohort = [r for r in audit['rows'] if r['historical_prior_id'] == 6]
    assert len(cohort) == 153
    rows = []
    missing = []
    schema = Counter()
    for record in cohort:
        document = json.loads(Path(record['trajectory']).read_text())
        batches = []
        for index, step in enumerate(document['steps']):
            if step.get('source') != 'agent':
                continue
            commands = '\n'.join(str(c.get('arguments', {}).get('keystrokes', ''))
                for c in step.get('tool_calls', []))
            observed = '\n'.join(str(r.get('content', ''))
                for r in (step.get('observation') or {}).get('results', []))
            if not commands.strip() or not observed.strip():
                schema['empty_command_or_observation'] += 1
                continue
            if POLL.match(commands.strip()):
                schema['pure_poll_heuristic_excluded'] += 1
                continue
            batches.append(dict(command=commands, output=observed))
            if len(batches) == 8:
                features = score(batches[-5:])
                rows.append(dict(record_id=record['record_id'], task=record['task'],
                    cut_step_index=index, historical_reward=record['historical_reward'],
                    alarm=features['score'] >= .6, **features))
                break
        else:
            missing.append(dict(record_id=record['record_id'], task=record['task'],
                historical_reward=record['historical_reward'], reason='Fewer than eight eligible actual batches'))
    failed = [r for r in rows if r['historical_reward'] == 0]
    passed = [r for r in rows if r['historical_reward'] == 1]
    group = defaultdict(list)
    for row in rows:
        group[row['task']].append(row)
    task_ranks = []
    for task, selected in sorted(group.items()):
        result = auc([r['score'] for r in selected if r['historical_reward'] == 0],
            [r['score'] for r in selected if r['historical_reward'] == 1])
        if result is not None:
            task_ranks.append(dict(task=task, failure_AUC=result))
    rng = np.random.default_rng(2026103801)
    values = np.array([r['failure_AUC'] for r in task_ranks])
    interval = np.quantile(rng.choice(values, size=(20000, len(values))).mean(axis=1), [.025, .975]).tolist() if len(values) else None
    alarms = [r for r in rows if r['alarm']]
    report = dict(at=datetime.now(timezone.utc).isoformat(), phase='one_frozen_detector_readout_complete',
        registration=str(REGISTRATION), cohort_size=153, covered=len(rows), missing=len(missing),
        covered_successes=len(passed), covered_failures=len(failed),
        fixed_alarm_count=len(alarms),
        failure_detection_rate=sum(r['alarm'] for r in failed) / len(failed) if failed else None,
        success_false_alarm_rate=sum(r['alarm'] for r in passed) / len(passed) if passed else None,
        baseline_success_given_alarm=float(np.mean([r['historical_reward'] for r in alarms])) if alarms else None,
        global_failure_AUC=auc([r['score'] for r in failed], [r['score'] for r in passed]),
        same_task_failure_macro_AUC=float(values.mean()) if len(values) else None,
        same_task_contrast_task_count=len(values), task_bootstrap95=interval,
        public_test_summaries_available=sum(r['public_test_stagnation'] is not None for r in rows),
        schema=dict(schema), task_ranks=task_ranks, rows=rows, missing_records=missing,
        new_model_API_GPU_VM_calls=0, parameters_fit=0,
        scope='Covered historical trajectories only; eligibility differs after excluding pure polling. Full return is a historical continuation label, not a restart label. No deploy gate based on global AUC alone.')
    OUTPUT.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ('rows', 'missing_records', 'task_ranks')}))


if __name__ == '__main__':
    main()
