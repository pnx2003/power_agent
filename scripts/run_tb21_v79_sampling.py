"""Three matched-budget MH arms: pure power, memory proposal, memory target."""

import argparse
import asyncio
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from harbor.models.job.config import JobConfig
from scripts.analyze_v68_results import events_for, result_metadata
from scripts.run_tb21_v78_diagnostics import ROOT, TASKS, build_config as build_v78
from power_agent.experience_sampling_ablation import ARMS, ExperienceSamplingAblation


MANIFEST = ROOT/'artifacts/v79_sampling_launch_20261007.json'
SOURCE = ROOT/'artifacts/v79_sampling_source_20261007'
PREFLIGHT = ROOT/'artifacts/v79_sampling_native_preflight_20261007.json'
RUNNER = ROOT/'scripts/run_tb21_v78_diagnostics.sh'
SEEDS = [(145, 202610790), (152, 202610791), (145, 202610792)]


def save(manifest):
    temp = MANIFEST.with_suffix('.tmp')
    temp.write_text(json.dumps(manifest, indent=2)+'\n')
    temp.replace(MANIFEST)


def alive(pid, marker=b'scripts.run_tb21_v78_diagnostics'):
    path = Path(f'/proc/{pid}/cmdline') if pid else None
    return bool(path and path.exists() and marker in path.read_bytes())


def build_config(arm, host, seed, memory):
    config = build_v78('mh', host, seed, memory)
    name = f'tb21-v79-{arm}-seed{seed}-remote{host}-pilot8-20261007'
    config.job_name = name
    agent = config.agents[0]
    agent.name = f'v79-{arm}'
    agent.import_path = 'power_agent.experience_sampling_ablation:ExperienceSamplingAblation'
    agent.concurrency_group = name
    agent.override_timeout_sec = 7200
    agent.max_timeout_sec = None
    use_memory, beta = ARMS[arm]
    agent.kwargs.update(sampling_arm=arm, experience_use_guide=use_memory,
        experience_beta=beta, fixed_alpha=1.5, public_review_limit=0,
        sampling_budget_sec=7200, sampling_boundary_reserve_sec=180,
        proposal_temperature=1., incumbent_temperature=1.,
        exact_global_cut_probability=1., exact_cut_window=0)
    return config


def prepare():
    if MANIFEST.exists():
        return json.loads(MANIFEST.read_text())
    SOURCE.mkdir(parents=True, exist_ok=True)
    for directory in ('power_agent', 'scripts'):
        shutil.copytree(ROOT/directory, SOURCE/directory,
            ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    memory = SOURCE/'compiled_training_experience.json'
    shutil.copyfile(ROOT/'artifacts/v78_source_20261006/compiled_training_experience.json', memory)
    cells = []
    arms = list(ARMS)
    for index, (host, seed) in enumerate(SEEDS):
        # Rotate arm order across seeds; all arms see identical task order within a seed.
        for arm in arms[index:]+arms[:index]:
            config = build_config(arm, host, seed, memory)
            tasks = TASKS[index:]+TASKS[:index]
            config.datasets[0].task_names = tasks
            path = ROOT/'artifacts'/f'{config.job_name}.json'
            path.write_text(config.model_dump_json(indent=2)+'\n')
            cells.append(dict(arm=arm, host=host, seed=seed, config=str(path),
                job=str(ROOT/'jobs'/config.job_name), log=str(ROOT/'logs'/f'{config.job_name}.log'),
                source_snapshot=str(SOURCE), pid=None, expected_tasks=len(TASKS), status='prepared'))
    manifest = dict(created_at=datetime.now(timezone.utc).isoformat(), status='prepared',
        source_snapshot=str(SOURCE), tasks=TASKS, seeds=SEEDS, arms=list(ARMS),
        total_trials=72, trials_per_arm=24, concurrency_per_host=2,
        agent_timeout_sec=7200, sampling_budget_sec=7200, returned_token_limit=65536,
        max_turns=80, alpha=1.5, beta=dict(pure=0., proposal=0., tilted=.5),
        cut_law='uniform_over_restorable_policy_tokens', mcmc_steps_per_2048_tokens=2,
        proposal_temperature=1., development_pilot=True, hidden_verifier_used_online=False,
        budget_policy='equal caps; measure generated, input, cached tokens, decode and scoring request counts/time, rejected proposals and environment overhead',
        initial_trajectory_policy='same context as each arm proposal; fixed within the run',
        experience_compilation_cost_scope='shared frozen v78 preprocessing; report separately', cells=cells)
    save(manifest)
    return manifest


async def probe():
    checks = []
    memory = ROOT/'artifacts/v78_source_20261006/compiled_training_experience.json'
    for host in (145, 152):
        for arm in ARMS:
            spec = build_config(arm, host, 202610799, memory).agents[0]
            agent = ExperienceSamplingAblation(logs_dir=ROOT/'artifacts'/f'v79_probe_{host}_{arm}',
                model_name=spec.model_name, **spec.kwargs)
            guide = ('\n<terminal_experience>Inspect observed errors before choosing a repair.</terminal_experience>\n'
                     if ARMS[arm][0] else '')
            agent._llm.configure_experience(guide, 1.5, ARMS[arm][1])
            response = await agent._llm.continue_action_response(
                prompt='Return JSON with commands=[] and task_complete=false.'+guide,
                message_history=[], prefix_token_ids=[], prefix_proposal_logprobs=[],
                prefix_base_logprobs=[], prefix_target_logprobs=[], max_new_tokens=32,
                sampling_temperature=1., seed=202610799)
            scores = response.extra['experience_scores']
            target = response.extra['target_logprobs']
            p0 = scores['new_original_logprobs'] or scores['new_memory_logprobs']
            pm = scores['new_memory_logprobs']
            beta = ARMS[arm][1]
            expected = [(1.5-beta)*a+beta*b for a,b in zip(p0,pm,strict=True)]
            assert target and len(target)==len(response.completion_token_ids)
            assert all(math.isfinite(v) for v in target)
            assert max(abs(a-b) for a,b in zip(target,expected,strict=True)) < 1e-10
            assert scores['original_score_requested'] == ARMS[arm][0]
            assert agent.returned_budget.used == len(target)
            checks.append(dict(host=host, arm=arm, aligned=True, tokens=len(target),
                compute=agent._llm.sampling_compute, input_tokens=response.usage.prompt_tokens))
            await agent._llm._client.aclose()
    PREFLIGHT.write_text(json.dumps(dict(at=datetime.now(timezone.utc).isoformat(),
        passed=True, scope='synthetic probability alignment and compute accounting, not benchmark performance',
        checks=checks), indent=2)+'\n')
    print(json.dumps(checks, indent=2), flush=True)


def status():
    manifest = json.loads(MANIFEST.read_text())
    full_path = ROOT/'artifacts/v79_sampling_full89_launch_20261007.json'
    full = json.loads(full_path.read_text()) if full_path.exists() else None
    results = {arm: [] for arm in ARMS}
    cells = []
    for cell in manifest['cells'] + (full['cells'] if full else []):
        attempts = [events_for(result_metadata(p)) for p in Path(cell['job']).glob('*/result.json')]
        for row in attempts:
            row.update(seed=cell['seed'], host=cell['host'])
            event_path = Path(row['result']).parent/'agent/cumulative_mcmc_events.jsonl'
            if event_path.exists():
                for line in event_path.open():
                    if '"experience_sampling_compute_summary"' in line[:180]:
                        row['compute'] = json.loads(line)
        results[cell['arm']].extend(attempts)
        cells.append(dict(arm=cell['arm'], host=cell['host'], seed=cell['seed'],
            status=cell['status'], alive=alive(cell['pid']), finished=len(attempts),
            passed=sum(r['reward']==1 and r['exception'] is None for r in attempts)))
    summaries = {}
    for arm, rows in results.items():
        latest = {}
        for row in rows:
            key = (row['task'], row['seed'])
            if key not in latest or (row['finished_at'] or '') > (latest[key]['finished_at'] or ''):
                latest[key] = row
        summaries[arm] = dict(attempts=len(rows), passed=sum(r['reward']==1 and r['exception'] is None for r in latest.values()),
            completed_slots=len(latest),
            errors=sum(r['exception'] is not None for r in rows),
            output_tokens=sum(r['n_output_tokens'] for r in rows),
            input_tokens=sum(r['n_input_tokens'] for r in rows), cache_tokens=sum(r['n_cache_tokens'] for r in rows),
            mh_proposals=sum(r.get('sampling', {}).get('proposals', 0) for r in rows),
            mh_accepts=sum(r.get('sampling', {}).get('accepts', 0) for r in rows),
            compute={key:sum(r.get('compute', {}).get(key, 0) for r in rows) for key in
                ('model_requests', 'proposal_generation_requests', 'base_score_requests',
                 'proposal_generation_time_sec', 'base_score_time_sec')})
    report = dict(at=datetime.now(timezone.utc).isoformat(), expected_per_arm=267 if full else 24,
                  arms=summaries, cells=cells, task_results=results, development_pilot=not bool(full),
                  full_queue_status=full['status'] if full else None)
    output = ROOT/'artifacts'/('v79_sampling_full89_current_results_20261007.json' if full
                              else 'v79_sampling_current_results_20261007.json')
    temp = output.with_suffix('.tmp')
    temp.write_text(json.dumps(report, indent=2)+'\n')
    temp.replace(output)
    return report


def schedule():
    manifest = json.loads(MANIFEST.read_text())
    while True:
        for cell in manifest['cells']:
            if cell['status'] == 'running' and not alive(cell['pid']):
                finished = len(list(Path(cell['job']).glob('*/result.json')))
                cell['status'] = 'finished' if finished >= cell['expected_tasks'] else 'stopped_incomplete'
        for cell in manifest['cells']:
            if cell['status'] != 'prepared':
                continue
            active = sum(c['host']==cell['host'] and alive(c['pid']) for c in manifest['cells'])
            if active >= manifest['concurrency_per_host']:
                continue
            if Path(cell['job']).exists():
                raise RuntimeError(f"Refusing duplicate job: {cell['job']}")
            with Path(cell['log']).open('ab') as stream:
                proc = subprocess.Popen(['bash', str(RUNNER), '--config-plan', cell['config'], '--run'],
                    cwd=ROOT, env=dict(os.environ, V78_SOURCE_SNAPSHOT=cell['source_snapshot']),
                    stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
            cell.update(pid=proc.pid, status='running', launched_at=datetime.now(timezone.utc).isoformat())
            save(manifest)
            print(json.dumps(dict(arm=cell['arm'], seed=cell['seed'], pid=proc.pid)), flush=True)
        report = status()
        manifest['updated_at'] = report['at']
        if all(c['status'] in ('finished', 'stopped_incomplete') for c in manifest['cells']):
            manifest['status'] = 'finished' if all(c['status']=='finished' for c in manifest['cells']) else 'finished_with_incomplete_cells'
            save(manifest)
            return
        manifest['status'] = 'running'
        save(manifest)
        time.sleep(120)


def launch():
    if not PREFLIGHT.exists() or not json.loads(PREFLIGHT.read_text())['passed']:
        raise RuntimeError('Run --probe successfully before launching benchmark trials')
    manifest = prepare()
    if alive(manifest.get('scheduler_pid'), b'scripts.run_tb21_v79_sampling'):
        print(json.dumps(dict(scheduler_pid=manifest['scheduler_pid'], reused=True)))
        return
    if manifest['status'].startswith('finished'):
        print(json.dumps(dict(status=manifest['status'], reused=True)))
        return
    log = ROOT/'logs/v79_sampling_scheduler_20261007.log'
    with log.open('ab') as stream:
        proc = subprocess.Popen([sys.executable, '-m', 'scripts.run_tb21_v79_sampling', '--schedule'],
            cwd=ROOT, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
    manifest.update(scheduler_pid=proc.pid, scheduler_log=str(log), status='scheduled')
    save(manifest)
    print(json.dumps(dict(scheduler_pid=proc.pid, manifest=str(MANIFEST), total_trials=72)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('prepare', 'probe', 'launch', 'schedule', 'status'):
        parser.add_argument('--'+name, action='store_true')
    args = parser.parse_args()
    if args.probe:
        asyncio.run(probe())
    elif args.schedule:
        schedule()
    elif args.launch:
        launch()
    elif args.status:
        print(json.dumps(status(), indent=2))
    else:
        print(json.dumps(prepare(), indent=2))
