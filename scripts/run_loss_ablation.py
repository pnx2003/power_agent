"""Run the frozen six-task loss cohort; report every arm without best-of selection."""

import argparse
import asyncio
import json
import math
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def write_json(path, data):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, indent=2) + '\n')
    temporary.replace(path)


def cases(config):
    for index, task in enumerate(config['tasks']):
        arms = config['arms']
        offset = index % len(arms)
        for arm in arms[offset:] + arms[:offset]:
            yield task, arm


def trial_config(config, directory, task, arm):
    from harbor.models.trial.config import TrialConfig

    ordinary = arm.startswith('ordinary_')
    kwargs = dict(
        api_base=config['api_base'], parser_name='json', record_terminal_session=False,
        collect_rollout_details=True, temperature=1.0 if arm == 'ordinary_t1' else 0.5,
        max_turns=config['max_turns'], sampling_budget_sec=config['sampling_budget_sec'],
        sampling_boundary_reserve_sec=config['sampling_boundary_reserve_sec'],
    )
    if ordinary:
        agent_path = 'power_agent.budgeted_terminus:BudgetedTerminus2'
        kwargs['model_info'] = dict(max_input_tokens=262144, max_output_tokens=config['max_tokens'],
                                    input_cost_per_token=0, output_cost_per_token=0,
                                    litellm_provider='openai', mode='chat')
        kwargs['llm_kwargs'] = dict(max_tokens=config['max_tokens'],
                                    timeout=config['request_timeout_sec'], seed=config['sampling_seed'])
    else:
        agent_path = 'power_agent.artifact_mcmc_power:ArtifactMCMCPower'
        kwargs.update(
            block_size=config['block_size'], mcmc_steps=config['mcmc_steps'],
            fixed_alpha=config['fixed_alpha'], proposal_temperature=config['proposal_temperature'],
            sampling_seed=config['sampling_seed'], score_mode='strict_full_score',
            defer_mcmc_while_busy=arm == 'mcmc_busy',
            llm_kwargs=dict(max_tokens=config['max_tokens'],
                            request_timeout_sec=config['request_timeout_sec'],
                            tokenizer_path=config['tokenizer_path']),
        )
    return TrialConfig.model_validate(dict(
        task={'path': str(Path(config['task_root']) / task)},
        trial_name=f'{task}--{arm}', trials_dir=str(directory),
        environment_build_timeout_multiplier=10, environment=config['environment'],
        agent={'import_path': agent_path, 'model_name': config['model_name'],
               'override_timeout_sec': config['agent_timeout_sec'], 'kwargs': kwargs},
        artifacts=['/app'],
    ))


def phase_seconds(result, phase):
    timing = result.get(phase) or {}
    if not timing.get('started_at') or not timing.get('finished_at'):
        return None
    return (datetime.fromisoformat(timing['finished_at'])
            - datetime.fromisoformat(timing['started_at'])).total_seconds()


def event_metrics(path):
    counts, seconds = Counter(), Counter()
    samples, saved = {}, {0}
    issues, selected = [], None
    alpha, prefix, loaded = None, None, None
    accepted = root_cuts = output_limits = tool_commands = 0
    stop_reason = None
    if not path.exists():
        return {}
    with path.open() as stream:
        for line in stream:
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                if line.endswith('\n'):
                    issues.append('malformed complete event')
                continue
            kind = event['event']
            counts[kind] += 1
            seconds[kind] += event.get('wall_seconds', 0)
            if kind == 'root_snapshot':
                alpha = event['alpha']
            elif kind == 'sample':
                samples[event['sample_id']] = (math.fsum(event['base_logprobs']),
                                               math.fsum(event['proposal_logprobs']))
                output_limits += len(event['completion_token_ids']) >= 80000
            elif kind == 'checkpoint_saved':
                saved.add(event['sample_id'])
            elif kind == 'checkpoint_loaded':
                loaded = event['sample_id']
                if loaded not in saved:
                    issues.append('loaded unsaved prefix')
            elif kind == 'prefix_reused':
                prefix = event['context_sample_ids']
                if loaded != (prefix[-1] if prefix else 0) or event['prefix_commands_reexecuted']:
                    issues.append('prefix/environment mismatch or replay')
            elif kind == 'turn_execution':
                tool_commands += event['command_count']
            elif kind == 'proposal':
                current, proposed = event['current_sample_ids'], event['proposed_sample_ids']
                cut = event['cut_point']
                root_cuts += cut == 0
                accepted += event['accepted']
                seconds['proposal'] += event['proposal_wall_seconds']
                current_cuts = [i for i in range(len(current)) if i == 0 or current[i - 1] in saved]
                proposed_cuts = [i for i in range(len(proposed)) if i == 0 or proposed[i - 1] in saved]
                if (current_cuts != event['current_cut_points'] or
                        proposed_cuts != event['proposed_cut_points'] or
                        current[:cut] != proposed[:cut] or current[:cut] != prefix):
                    issues.append('proposal cut/prefix mismatch')
                if any(i not in samples for i in current + proposed):
                    issues.append('proposal references unrecorded sample')
                    continue
                ratio = (alpha * (math.fsum(samples[i][0] for i in proposed)
                                  - math.fsum(samples[i][0] for i in current))
                         + math.fsum(samples[i][1] for i in current)
                         - math.fsum(samples[i][1] for i in proposed)
                         + math.log(len(current_cuts) / len(proposed_cuts)))
                if (not math.isclose(ratio, event['log_acceptance_ratio'], abs_tol=1e-6)
                        or event['accepted'] != (event['log_uniform'] < min(0, ratio))):
                    issues.append('MH probability/decision mismatch')
            elif kind == 'environment_promoted':
                selected = event['selected_sample_ids']
                stop_reason = event['stop_reason']
    retained_path = path.parent / 'accepted_state.json'
    retained = json.loads(retained_path.read_text()) if retained_path.exists() else {}
    if selected is not None and selected != retained.get('selected_sample_ids'):
        issues.append('promoted/retained transcript mismatch')
    return dict(events=dict(counts), phase_seconds=dict(seconds), mh_accepted=accepted,
                mh_root_cuts=root_cuts, output_limit_samples=output_limits,
                selected_turns=len(retained.get('selected_sample_ids', [])),
                tool_commands=tool_commands, stop_reason=stop_reason,
                audit_issues=issues)


def trial_metrics(directory):
    result_path = directory / 'result.json'
    result = json.loads(result_path.read_text()) if result_path.exists() else {}
    failure_path = directory / 'runner_error.json'
    failure = json.loads(failure_path.read_text()) if failure_path.exists() else None
    agent = result.get('agent_result') or {}
    rewards = (result.get('verifier_result') or {}).get('rewards') or {}
    metadata = agent.get('metadata') or {}
    ordinary = metadata.get('loss_ablation_budget', {})
    return dict(path=str(directory), finished=bool(result.get('finished_at') or failure),
                reward=rewards.get('reward'), exception=result.get('exception_info') or failure,
                input_tokens=agent.get('n_input_tokens'), output_tokens=agent.get('n_output_tokens'),
                agent_seconds=phase_seconds(result, 'agent_execution'),
                setup_seconds=phase_seconds(result, 'environment_setup'),
                verifier_seconds=phase_seconds(result, 'verifier'),
                ordinary=ordinary,
                sampling=event_metrics(directory / 'agent/cumulative_mcmc_events.jsonl'))


def summarize(directory):
    config = json.loads((directory / 'manifest.json').read_text())
    rows = [dict(task=task, arm=arm, **trial_metrics(directory / f'{task}--{arm}'))
            for task, arm in cases(config)]
    arms = {}
    for arm in config['arms']:
        matching = [row for row in rows if row['arm'] == arm]
        arms[arm] = dict(
            planned=len(matching), finished=sum(row['finished'] for row in matching),
            scored=sum(row['reward'] is not None for row in matching),
            successes=sum(row['reward'] == 1 for row in matching),
            output_tokens=sum(row['output_tokens'] or 0 for row in matching),
            agent_seconds=sum(row['agent_seconds'] or 0 for row in matching),
        )
    contrasts = {}
    by_case = {(row['task'], row['arm']): row for row in rows}
    for reference, treatment, label in [
        ('ordinary_t1', 'ordinary_t05', 'temperature'),
        ('ordinary_t05', 'mcmc', 'mcmc_plus_adapter'),
        ('mcmc', 'mcmc_busy', 'busy_scheduling'),
    ]:
        paired = [(task, by_case[task, reference]['reward'], by_case[task, treatment]['reward'])
                  for task in config['tasks']]
        paired = [row for row in paired if row[1] is not None and row[2] is not None]
        contrasts[label] = dict(reference=reference, treatment=treatment,
                               paired_tasks=len(paired),
                               gains=[task for task, a, b in paired if b > a],
                               losses=[task for task, a, b in paired if b < a])
    report = dict(timestamp=datetime.now(timezone.utc).isoformat(), arms=arms,
                  contrasts=contrasts, historical=config['historical_losses'], trials=rows,
                  interpretation=config['interpretation'])
    write_json(directory / 'summary.json', report)
    columns = config['arms']
    lines = ['# Loss Ablation v15', '', '| Task | full2 | old method | ' + ' | '.join(columns) + ' |',
             '| --- | --- | --- | ' + ' | '.join('---' for _ in columns) + ' |']
    for task in config['tasks']:
        values = []
        for arm in columns:
            row = by_case[task, arm]
            values.append(str(row['reward']) if row['reward'] is not None
                          else ('unscored' if row['finished'] else 'pending'))
        lines.append('| ' + task + ' | 1 | 0 | ' + ' | '.join(values) + ' |')
    lines += ['', *config['interpretation'], '', 'Detailed costs and paired contrasts: summary.json', '']
    (directory / 'summary.md').write_text('\n'.join(lines))
    return report


async def run(config, directory):
    from harbor.trial.trial import Trial

    semaphore = asyncio.Semaphore(config['concurrency'])

    async def one(task, arm):
        async with semaphore:
            trial_dir = directory / f'{task}--{arm}'
            print(json.dumps(dict(event='trial_start', task=task, arm=arm)), flush=True)
            try:
                trial = await Trial.create(trial_config(config, directory, task, arm))
                await trial.run()
            except Exception as error:
                trial_dir.mkdir(exist_ok=True)
                write_json(trial_dir / 'runner_error.json',
                           dict(exception_type=type(error).__name__, message=str(error)))
            report = summarize(directory)
            row = next(r for r in report['trials'] if r['task'] == task and r['arm'] == arm)
            print(json.dumps(dict(event='trial_end', task=task, arm=arm,
                                  reward=row['reward'], exception=bool(row['exception']),
                                  audit_issues=row['sampling'].get('audit_issues', []))), flush=True)

    done = asyncio.Event()

    async def monitor():
        while not done.is_set():
            try:
                await asyncio.wait_for(done.wait(), timeout=3600)
            except TimeoutError:
                report = summarize(directory)
                issues = {r['path']: r['sampling']['audit_issues'] for r in report['trials']
                          if r['sampling'].get('audit_issues')}
                print(json.dumps(dict(event='hourly_audit', arms=report['arms'], issues=issues)), flush=True)

    watcher = asyncio.create_task(monitor())
    try:
        await asyncio.gather(*(one(task, arm) for task, arm in cases(config)))
    finally:
        done.set()
        await watcher
    summarize(directory)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/loss_ablation_v15.json')
    parser.add_argument('--validate-only', action='store_true')
    parser.add_argument('--summarize', type=Path)
    args = parser.parse_args()
    if args.summarize:
        print(json.dumps(summarize(args.summarize)['arms'], indent=2))
        return
    config = json.loads(args.config.read_text())
    config['environment'] = json.loads((ROOT / config['environment_template']).read_text())['environment']
    config['environment']['kwargs'].update(config.get('environment_overrides', {}))
    historical = json.loads(Path(config['historical_comparison']).read_text())['rows']
    config['historical_losses'] = [{k: row[k] for k in ('task', 'ours', 'baseline')}
                                   for row in historical if row['task'] in config['tasks']]
    if (len(config['historical_losses']) != len(config['tasks']) or
            any(row['ours']['reward'] != 0 or row['baseline']['reward'] != 1
                for row in config['historical_losses'])):
        raise ValueError('The frozen cohort must contain only the six full2 success losses')
    config['interpretation'] = [
        'One attempt per task and arm; no verifier-based selection or automatic task retries.',
        'Matched wall-time caps, not matched realized tokens. Pending is not failure.',
        'T1 vs T0.5 isolates temperature in ordinary Terminus2 under this budget.',
        'Ordinary T0.5 vs MCMC measures MCMC plus adapter/context/checkpoint differences.',
        'MCMC vs MCMC-busy changes only state-dependent proposal scheduling.',
        'Busy scheduling is an Agent-specific heuristic, not an unchanged exact paper kernel.',
        'Old vs new MCMC bundles timeout repair, turn-cap removal and MH 10 to 2; not separately identified.',
        'The historical full2 budget was 7200 s, so fresh controls are required.',
        'Six selected losses and one attempt do not establish a full-benchmark gain or statistical significance.',
        'Tokens consumed by interrupted API requests may be missing from client usage totals.',
    ]
    directory = ROOT / 'jobs' / config['job_name']
    for task, arm in cases(config):
        if not (Path(config['task_root']) / task / 'task.toml').is_file():
            raise ValueError(f'Missing task: {task}')
        trial_config(config, directory, task, arm)
    print(json.dumps(dict(event='validated', trials=len(list(cases(config))), directory=str(directory))), flush=True)
    if args.validate_only:
        return
    from dotenv import load_dotenv
    from power_agent.artifact_mcmc_power import ArtifactMCMCPower
    from power_agent.budgeted_terminus import BudgetedTerminus2

    load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env')
    config['version'] = ArtifactMCMCPower.version(None)
    config['ordinary_version'] = BudgetedTerminus2.version(None)
    config['started_at'] = datetime.now(timezone.utc).isoformat()
    directory.mkdir(parents=True, exist_ok=False)
    write_json(directory / 'manifest.json', config)
    source_dir = directory / 'source'
    source_dir.mkdir()
    for name in ['artifact_mcmc_power.py', 'budgeted_terminus.py',
                 'cumulative_mcmc_power.py', 'incremental_mcmc_power_smc.py']:
        shutil.copy2(ROOT / 'power_agent' / name, source_dir / name)
    shutil.copy2(Path(__file__), source_dir / Path(__file__).name)
    summarize(directory)
    asyncio.run(run(config, directory))


if __name__ == '__main__':
    main()
