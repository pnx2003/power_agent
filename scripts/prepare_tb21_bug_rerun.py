"""Freeze bug-affected and unfinished tasks without selecting by reward."""

import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def classify_trial(directory, max_tokens=80000, *, preserve_completed=False, rerun=False):
    result_path = directory / 'result.json' if directory else None
    result = json.loads(result_path.read_text()) if result_path and result_path.exists() else {}
    agent = result.get('agent_result') or {}
    metadata = (agent.get('metadata') or {}).get('cumulative_mcmc_power', {})
    stop = metadata.get('sampler_stop_reason')
    exception = (result.get('exception_info') or {}).get('exception_type')
    if preserve_completed:
        reward = ((result.get('verifier_result') or {}).get('rewards') or {}).get('reward')
        # Remote scoring can persist a reward before cleanup finishes or is cancelled.
        if reward is not None:
            return 'retained', [], result
        if not result.get('finished_at') or stop == 'CancelledError' or exception == 'CancelledError':
            return 'continuation', ['unfinished_or_user_cancelled'], result
        if rerun:
            return 'bug_rerun', ['explicit_unscored_bug_rerun'], result
        return 'retained', [], result
    if not result.get('finished_at') or stop == 'CancelledError' or exception == 'CancelledError':
        return 'continuation', ['unfinished_or_user_cancelled'], result
    reasons = []
    if exception:
        reasons.append('unscored_execution_or_verifier_error')
    if stop == 'RuntimeError':
        reasons.append('sampler_runtime_abort')
    events = directory / 'agent/cumulative_mcmc_events.jsonl'
    if events.exists():
        for line in events.open():
            event = json.loads(line)
            if event['event'] == 'generation_incomplete' and not event.get('discarded'):
                if 'incomplete_generation_recorded_as_turn' not in reasons:
                    reasons.append('incomplete_generation_recorded_as_turn')
            if (event['event'] == 'sample'
                    and len(event.get('completion_token_ids') or []) >= max_tokens
                    and 'parsing errors:' in event.get('observation', '')):
                reasons.append('truncated_generation_parsed_as_action')
                break
    return ('bug_rerun' if reasons else 'retained'), reasons, result


def prepare(source, output_config, manifest_path, *,
            job_name='artifact-mcmc-power-v16-bug-rerun-20260909',
            previous_manifest=None, allow_eol_bullseye=False,
            preserve_completed=False, rerun_tasks=()):
    config = json.loads((source / 'config.json').read_text())
    rerun_tasks = set(rerun_tasks)
    if rerun_tasks and not preserve_completed:
        raise ValueError('Explicit reruns require preserve_completed mode')
    unknown = rerun_tasks - set(config['datasets'][0]['task_names'])
    if unknown:
        raise ValueError(f'Unknown rerun tasks: {sorted(unknown)}')
    paths = {p.name.split('__')[0]: p for p in source.iterdir()
             if p.is_dir() and (p / 'config.json').exists()}
    rows = []
    for task in config['datasets'][0]['task_names']:
        directory = paths.get(task)
        cohort, reasons, result = classify_trial(
            directory, preserve_completed=preserve_completed, rerun=task in rerun_tasks)
        reward = ((result.get('verifier_result') or {}).get('rewards') or {}).get('reward')
        rows.append(dict(task=task, cohort=cohort, reasons=reasons,
                         source_trial=str(directory) if directory else None, source_reward=reward,
                         source_exception=(result.get('exception_info') or {}).get('exception_type')))
    if previous_manifest is not None:
        previous = json.loads(previous_manifest.read_text())
        current_tasks = {row['task'] for row in rows}
        rows.extend(row for row in previous['tasks'] if row['task'] not in current_tasks)
    selected = [row['task'] for row in rows if row['cohort'] != 'retained']
    config['job_name'] = job_name
    config['datasets'][0]['task_names'] = selected
    config['environment']['kwargs']['durable_exec'] = True
    config['environment']['kwargs']['score_before_artifact_collection'] = True
    config['artifacts'] = []
    if allow_eol_bullseye:
        config['environment']['kwargs']['allow_eol_bullseye'] = True
    config['retry'] = dict(max_retries=2, include_exceptions=[
        'AgentBayTransportError', 'AgentBayImagePreflightError', 'AgentBayImagePullTimeout',
        'DownloadVerifierDirError', 'EnvironmentStartTimeoutError', 'AgentSetupTimeoutError',
    ])
    manifest = dict(
        timestamp=datetime.now(timezone.utc).isoformat(), source_job=str(source),
        rerun_job=str(Path(config['jobs_dir']) / config['job_name']),
        counts=dict(Counter(row['cohort'] for row in rows)), tasks=rows,
        selection_rule=(
            'Preserve every scored result and completed error; select unfinished/cancelled tasks '
            'and explicitly listed unscored bug reruns. Reward value is not used.'
            if preserve_completed else
            'Runtime abort, unscored error, incomplete generation recorded as a turn, capped output parsed as action, or unfinished; reward is not used.'),
        explicit_rerun_tasks=sorted(rerun_tasks),
        aggregation_rule='Use the corrected run for bug_rerun and continuation tasks, even if its reward is lower; retain source results for other tasks. Never take max across runs.',
        retry_rule='At most two infrastructure retries. No retry for reward 0, IncompleteGenerationError, generic RuntimeError, or verifier timeout.',
    )
    for path, data in [(output_config, config), (manifest_path, manifest)]:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2) + '\n')
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=ROOT / 'jobs/artifact-mcmc-power-full-tb21-v15-mh2-20260908')
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/artifact_mcmc_v16_bug_rerun.json')
    parser.add_argument('--manifest', type=Path, default=ROOT / 'docs/v16_bug_rerun_manifest.json')
    parser.add_argument('--job-name', default='artifact-mcmc-power-v16-bug-rerun-20260909')
    parser.add_argument('--previous-manifest', type=Path)
    parser.add_argument('--allow-eol-bullseye', action='store_true')
    parser.add_argument('--preserve-completed', action='store_true')
    parser.add_argument('--rerun-task', action='append', default=[])
    args = parser.parse_args()
    report = prepare(args.source, args.config, args.manifest, job_name=args.job_name,
                     previous_manifest=args.previous_manifest, allow_eol_bullseye=args.allow_eol_bullseye,
                     preserve_completed=args.preserve_completed, rerun_tasks=args.rerun_task)
    print(json.dumps({k: report[k] for k in ['counts', 'rerun_job', 'selection_rule']}, indent=2))


if __name__ == '__main__':
    main()
