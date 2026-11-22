"""Prepare a 24-trial efficiency pilot without changing the frozen v79 suite."""

import argparse
import asyncio
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import signal
import shutil
import subprocess
import sys
import time

from power_agent.efficient_experience_power import EfficientExperiencePower
from scripts.run_tb21_v78_diagnostics import ROOT, TASKS, build_config as build_v78
from scripts.run_tb21_v79_sampling import alive, RUNNER
from scripts.analyze_v68_results import result_metadata


SOURCE = ROOT/'artifacts/v80_efficiency_source_20261008'
MANIFEST = ROOT/'artifacts/v80_efficiency_launch_20261008.json'
ARMS = ('base', 'guide', 'mh')
OLD_MANIFEST = ROOT/'artifacts/v79_sampling_full89_launch_20261007.json'


def build_config(arm, memory, host=145, seed=202610790, tasks=None):
    config = build_v78(arm, host, seed, memory, tasks=tasks)
    name = f'tb21-v80-{arm}-seed{seed}-remote{host}-pilot8-20261008'
    config.job_name = name
    spec = config.agents[0]
    spec.name = f'v80-{arm}'
    spec.import_path = 'power_agent.efficient_experience_power:EfficientExperiencePower'
    spec.concurrency_group = name
    spec.override_timeout_sec = 7200
    spec.max_timeout_sec = None
    spec.kwargs.update(sampling_budget_sec=7200, sampling_boundary_reserve_sec=180,
        total_token_limit=65536, max_turns=80, block_size=4096, mcmc_steps=1,
        proposal_token_multiplier=.25, proposal_token_limit=8192,
        proposal_timeout_sec=90, proposal_budget_fraction=.1,
        exact_stop_search_on_terminal=True, fixed_alpha=1.5 if arm == 'mh' else 1.,
        experience_beta=.5 if arm == 'mh' else 1.,
        proposal_temperature=1., incumbent_temperature=1., public_review_limit=0)
    return config


def prepare():
    if MANIFEST.exists():
        return json.loads(MANIFEST.read_text())
    SOURCE.mkdir(parents=True, exist_ok=True)
    for folder in ('power_agent', 'scripts'):
        shutil.copytree(ROOT/folder, SOURCE/folder,
            ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    memory = SOURCE/'compiled_training_experience.json'
    shutil.copyfile(ROOT/'artifacts/v79_sampling_source_20261007/compiled_training_experience.json', memory)
    cells = []
    for arm in ARMS:
        config = build_config(arm, memory)
        path = ROOT/'artifacts'/f'{config.job_name}.json'
        path.write_text(config.model_dump_json(indent=2)+'\n')
        cells.append(dict(arm=arm, host=145, seed=202610790, config=str(path),
                          job=str(ROOT/'jobs'/config.job_name),
                          log=str(ROOT/'logs'/f'{config.job_name}.log'),
                          expected_tasks=len(TASKS), status='prepared', pid=None,
                          source_snapshot=str(SOURCE)))
    manifest = dict(created_at=datetime.now(timezone.utc).isoformat(), status='prepared',
        tasks=TASKS, arms=ARMS, total_trials=len(TASKS)*len(ARMS), cells=cells,
        source_snapshot=str(SOURCE), concurrency_per_host=2,
        shared_caps=dict(returned_tokens=65536, agent_seconds=7200, action_turns=80),
        mh_caps=dict(proposal_multiplier=.25, proposal_tokens=8192,
                     proposal_timeout_seconds=90, proposal_wall_fraction=.1,
                     mcmc_steps_per_4096_tokens=1),
        evaluation='development pilot; base/guide isolate guide gains, guide/MH assess incremental MH value at equal total caps; no hidden verifier online',
        v79_frozen_source_unchanged=True)
    MANIFEST.write_text(json.dumps(manifest, indent=2)+'\n')
    return manifest


def save(manifest):
    temp = MANIFEST.with_suffix('.tmp')
    temp.write_text(json.dumps(manifest, indent=2)+'\n')
    temp.replace(MANIFEST)


def prepare_two_hosts():
    manifest = prepare()
    if {c['host'] for c in manifest['cells']} == {145, 152}:
        return manifest
    if any(c.get('pid') or Path(c['job']).exists() for c in manifest['cells']):
        raise RuntimeError('Cannot repartition a pilot that has started')
    memory = SOURCE/'compiled_training_experience.json'
    cells = []
    for index, host in enumerate((145, 152)):
        tasks = TASKS[index*4:(index+1)*4]
        order = ARMS[index:]+ARMS[:index]
        for arm in order:
            config = build_config(arm, memory, host, 202610790+index, tasks)
            path = ROOT/'artifacts'/f'{config.job_name}.json'
            path.write_text(config.model_dump_json(indent=2)+'\n')
            cells.append(dict(arm=arm, host=host, seed=202610790+index,
                tasks=tasks, config=str(path), job=str(ROOT/'jobs'/config.job_name),
                log=str(ROOT/'logs'/f'{config.job_name}.log'), expected_tasks=len(tasks),
                status='prepared', pid=None, source_snapshot=str(SOURCE)))
    manifest.update(cells=cells, hosts=[145, 152], total_trials=24,
        host_assignment='Four tasks per host; each task runs all three arms on the same host and seed',
        updated_at=datetime.now(timezone.utc).isoformat())
    # Freeze the final launch code before any experiment workers import it.
    shutil.copyfile(Path(__file__), SOURCE/'scripts/run_tb21_v80_efficiency.py')
    save(manifest)
    return manifest


def suspend_old_queue():
    old = json.loads(OLD_MANIFEST.read_text())
    scheduler_pid = old.get('scheduler_pid')
    if alive(scheduler_pid, b'scripts.run_tb21_v79_full89'):
        os.kill(scheduler_pid, signal.SIGTERM)
        # The scheduler has no active trial itself; workers have separate sessions.
        for _ in range(20):
            if not alive(scheduler_pid, b'scripts.run_tb21_v79_full89'):
                break
            time.sleep(.1)
        if alive(scheduler_pid, b'scripts.run_tb21_v79_full89'):
            raise RuntimeError('Old scheduler did not stop')
    workers = []
    for cell in old['cells']:
        if not alive(cell.get('pid')):
            continue
        running = [p for p in Path(cell['job']).iterdir()
                   if p.is_dir() and (p/'config.json').exists() and not (p/'result.json').exists()]
        workers.append(dict(host=cell['host'], arm=cell['arm'], seed=cell['seed'],
            pid=cell['pid'], job=cell['job'], config=cell['config'],
            current_trials=[str(p) for p in running], status='draining_current_trial'))
    old.update(status='draining_current_trials_for_v80', scheduler_pid=None,
        previous_scheduler_pid=scheduler_pid, v80_launch_manifest=str(MANIFEST),
        suspended_at=datetime.now(timezone.utc).isoformat())
    OLD_MANIFEST.write_text(json.dumps(old, indent=2)+'\n')
    return workers


def drain_ready(worker):
    return all((Path(p)/'result.json').exists() for p in worker['current_trials'])


def drain_step(manifest):
    old = json.loads(OLD_MANIFEST.read_text())
    for worker in manifest.get('old_workers', []):
        if not alive(worker['pid']):
            worker['status'] = 'stopped'
            continue
        if not worker.get('stop_requested_at') and drain_ready(worker):
            # SIGINT lets asyncio/Harbor finalize any next trial whose setup
            # raced with this boundary. The captured active trial has finished.
            os.kill(worker['pid'], signal.SIGINT)
            worker['stop_requested_at'] = datetime.now(timezone.utc).isoformat()
            worker['status'] = 'stopping_at_trial_boundary'
    for cell in old['cells']:
        worker = next((w for w in manifest.get('old_workers', []) if w['config'] == cell['config']), None)
        if worker and worker['status'] == 'stopped':
            cell['status'] = 'suspended_after_current_trial'
            results = [result_metadata(p) for p in Path(cell['job']).glob('*/result.json')]
            cancelled = [r for r in results if (r['exception'] or {}).get('exception_type') == 'CancelledError']
            done = {r['task'] for r in results if r not in cancelled}
            cell['handoff_cancelled_setup_trials'] = [r['result'] for r in cancelled]
            cell['remaining_tasks'] = [t for t in json.loads(Path(cell['config']).read_text())['datasets'][0]['task_names']
                                       if t not in done]
    old['status'] = ('suspended_for_v80' if all(w['status'] == 'stopped' for w in manifest.get('old_workers', []))
                     else 'draining_current_trials_for_v80')
    old['updated_at'] = datetime.now(timezone.utc).isoformat()
    OLD_MANIFEST.write_text(json.dumps(old, indent=2)+'\n')


def host_active_count(manifest, host):
    return sum(c['host'] == host and alive(c.get('pid'))
               for c in manifest['cells']+manifest.get('old_workers', []))


def schedule():
    manifest = json.loads(MANIFEST.read_text())
    while True:
        drain_step(manifest)
        for cell in manifest['cells']:
            if cell['status'] == 'running' and not alive(cell['pid']):
                n = len(list(Path(cell['job']).glob('*/result.json')))
                cell['status'] = 'finished' if n >= cell['expected_tasks'] else 'stopped_incomplete'
            if cell['status'] != 'prepared' or host_active_count(manifest, cell['host']) >= 2:
                continue
            if Path(cell['job']).exists():
                raise RuntimeError(f"Refusing duplicate job: {cell['job']}")
            with Path(cell['log']).open('ab') as stream:
                proc = subprocess.Popen(['bash', str(RUNNER), '--config-plan', cell['config'], '--run'],
                    cwd=ROOT, env=dict(os.environ, V78_SOURCE_SNAPSHOT=str(SOURCE)),
                    stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                    start_new_session=True)
            cell.update(status='running', pid=proc.pid, launched_at=datetime.now(timezone.utc).isoformat())
            save(manifest)
            print(json.dumps({k:cell[k] for k in ('arm','host','pid')}), flush=True)
        manifest['updated_at'] = datetime.now(timezone.utc).isoformat()
        if all(c['status'] in ('finished', 'stopped_incomplete') for c in manifest['cells']):
            manifest['status'] = ('finished' if all(c['status'] == 'finished' for c in manifest['cells'])
                                  else 'finished_with_incomplete_cells')
            save(manifest)
            return
        manifest['status'] = ('running' if any(c['status'] == 'running' for c in manifest['cells'])
                              else 'waiting_for_current_v79_trials')
        save(manifest)
        time.sleep(10)


def launch():
    manifest = prepare_two_hosts()
    if alive(manifest.get('scheduler_pid'), b'scripts.run_tb21_v80_efficiency'):
        return dict(status=manifest['status'], scheduler_pid=manifest['scheduler_pid'], reused=True)
    preflight = ROOT/'artifacts/v80_efficiency_native_preflight_20261008.json'
    if not preflight.exists() or not json.loads(preflight.read_text())['passed']:
        raise RuntimeError('Native preflight must pass before launch')
    if 'old_workers' not in manifest:
        manifest['old_workers'] = suspend_old_queue()
        manifest['status'] = 'waiting_for_current_v79_trials'
        save(manifest)
    log = ROOT/'logs/v80_efficiency_scheduler_20261008.log'
    with log.open('ab') as stream:
        proc = subprocess.Popen([sys.executable, '-m', 'scripts.run_tb21_v80_efficiency', '--schedule'],
            cwd=ROOT, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
            start_new_session=True)
    manifest.update(scheduler_pid=proc.pid, scheduler_log=str(log))
    save(manifest)
    return dict(status=manifest['status'], scheduler_pid=proc.pid, total_trials=24, hosts=[145,152])


async def probe():
    checks = []
    memory = ROOT/'artifacts/v79_sampling_source_20261007/compiled_training_experience.json'
    for host in (145, 152):
        for arm in ARMS:
            spec = build_config(arm, memory, host).agents[0]
            agent = EfficientExperiencePower(logs_dir=ROOT/'artifacts'/f'v80_probe_{host}_{arm}',
                model_name=spec.model_name, **spec.kwargs)
            guide = '' if arm == 'base' else '\n<terminal_experience>Inspect errors before repairing.</terminal_experience>\n'
            agent._llm.configure_experience(guide, agent._fixed_alpha, agent._experience_beta)
            try:
                response = await agent._llm.continue_action_response(
                    prompt='Return JSON with commands=[] and task_complete=false.'+guide,
                    message_history=[], prefix_token_ids=[], prefix_proposal_logprobs=[],
                    prefix_base_logprobs=[], prefix_target_logprobs=[], max_new_tokens=32,
                    sampling_temperature=1., seed=202610800)
                scores = response.extra['experience_scores']
                pm = scores['new_memory_logprobs']
                p0 = scores['new_original_logprobs'] or pm
                expected = [(agent._fixed_alpha-agent._experience_beta)*a+agent._experience_beta*b
                            for a, b in zip(p0, pm, strict=True)]
                actual = response.extra['target_logprobs']
                assert actual and all(math.isfinite(v) for v in actual)
                assert len(actual) == len(response.completion_token_ids)
                assert max(abs(a-b) for a,b in zip(actual,expected,strict=True)) < 1e-10
                assert scores['original_score_requested'] == (arm == 'mh')
                assert agent.returned_budget.used == len(actual)
                checks.append(dict(host=host, arm=arm, tokens=len(actual),
                                   original_score_requested=scores['original_score_requested'],
                                   compute=agent._llm.sampling_compute))
            finally:
                await agent._llm._client.aclose()
    path = ROOT/'artifacts/v80_efficiency_native_preflight_20261008.json'
    path.write_text(json.dumps(dict(at=datetime.now(timezone.utc).isoformat(),
        passed=True, scope='probability and accounting probe; no accuracy claim', checks=checks), indent=2)+'\n')
    print(json.dumps(dict(passed=True, checks=len(checks), report=str(path))))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--probe', action='store_true')
    parser.add_argument('--launch', action='store_true')
    parser.add_argument('--schedule', action='store_true')
    args = parser.parse_args()
    if args.probe:
        asyncio.run(probe())
    elif args.schedule:
        schedule()
    elif args.launch:
        print(json.dumps(launch()))
    else:
        manifest = prepare()
        print(json.dumps(dict(manifest=str(MANIFEST), status=manifest['status'],
                              total_trials=manifest['total_trials'])))
