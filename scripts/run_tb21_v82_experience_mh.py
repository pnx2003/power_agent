"""Restore experience MH with matched mixed-target, memory-power and guide controls."""

import argparse
import asyncio
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import signal
import math
import subprocess
import sys
import time

from power_agent.practical_experience_mh import PracticalExperienceMH
from power_agent.factorial_artifact_mcmc_power import ExactPolicyState, PartialPolicyTurn
from power_agent.power_mh_kernel import log_mh_ratio
from scripts.analyze_v68_results import result_metadata
from scripts.audit_v79_efficiency import compare, summarize
from scripts.run_tb21_v79_sampling import ROOT, RUNNER, alive
from scripts.run_tb21_v80_efficiency import build_config as build_v80


SOURCE = ROOT/'artifacts/v82_experience_mh_source_20261009'
MANIFEST = ROOT/'artifacts/v82_experience_mh_launch_20261009.json'
RESULTS = ROOT/'artifacts/v82_experience_mh_results_20261009.json'
ARMS = ('memory_mh', 'mixed_mh', 'guide')
OLD_MANIFEST = ROOT/'artifacts/v81_practical_launch_20261009.json'
TASKS_BY_HOST = {
    145: ['compile-compcert', 'polyglot-c-py', 'build-pmars', 'nginx-request-logging'],
    152: ['financial-document-processor', 'llm-inference-batching-scheduler',
          'sqlite-with-gcov', 'portfolio-optimization'],
}


def build_config(arm, memory, host):
    if arm not in ARMS:
        raise ValueError('unknown pilot arm')
    seed = 202610790+(host == 152)
    config = build_v80('mh', memory, host, seed, TASKS_BY_HOST[host])
    name = f'tb21-v82-{arm}-remote{host}-pilot8-20261009'
    config.job_name = name
    spec = config.agents[0]
    spec.name = f'v82-{arm}'
    spec.import_path = 'power_agent.practical_experience_mh:PracticalExperienceMH'
    spec.concurrency_group = name
    spec.kwargs.update(sampling_mode=arm, meaningful_action_limit=128,
        mh_rewind_tokens=2048, mh_timeout_retries=2, mh_finishing_reserve_tokens=8192,
        max_turns=1000000, public_review_limit=0, mcmc_steps=1,
        proposal_token_multiplier=.5, proposal_token_limit=12288,
        proposal_timeout_sec=180, proposal_budget_fraction=.2)
    spec.kwargs.update(diagnostic_arm='guide' if arm == 'guide' else 'mh',
        fixed_alpha=1. if arm == 'guide' else 1.5,
        experience_beta={'guide': 1., 'mixed_mh': .5, 'memory_mh': 1.5}[arm])
    spec.kwargs['llm_kwargs']['max_tokens'] = 8192
    config.environment.import_path = 'power_agent.rotating_mirror_environment:RotatingMirrorAgentBayEnvironment'
    config.environment.kwargs.pop('registry_mirror', None)
    config.environment.kwargs['registry_mirrors'] = ['https://docker.1panel.live', 'https://docker.m.daocloud.io']
    return config


def save(manifest):
    temp = MANIFEST.with_suffix('.tmp')
    temp.write_text(json.dumps(manifest, indent=2)+'\n')
    temp.replace(MANIFEST)


def prepare():
    if MANIFEST.exists():
        return json.loads(MANIFEST.read_text())
    SOURCE.mkdir(parents=True, exist_ok=True)
    for folder in ('power_agent', 'scripts'):
        shutil.copytree(ROOT/folder, SOURCE/folder,
            ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    memory = SOURCE/'compiled_training_experience.json'
    shutil.copyfile(ROOT/'artifacts/v80_efficiency_source_20261008/compiled_training_experience.json', memory)
    cells = []
    for host in TASKS_BY_HOST:
        for arm in ARMS:
            config = build_config(arm, memory, host)
            path = ROOT/'artifacts'/f'{config.job_name}.json'
            path.write_text(config.model_dump_json(indent=2)+'\n')
            cells.append(dict(arm=arm, host=host, seed=config.agents[0].kwargs['sampling_seed'],
                tasks=TASKS_BY_HOST[host], expected_tasks=len(TASKS_BY_HOST[host]),
                config=str(path), job=str(ROOT/'jobs'/config.job_name),
                log=str(ROOT/'logs'/f'{config.job_name}.log'), source_snapshot=str(SOURCE),
                status='prepared', pid=None))
    manifest = dict(created_at=datetime.now(timezone.utc).isoformat(), status='prepared',
        cells=cells, total_trials=24, hosts=list(TASKS_BY_HOST), concurrency_per_host=2,
        source_snapshot=str(SOURCE), arms=ARMS,
        shared_caps=dict(returned_tokens=65536, agent_seconds=7200,
                         meaningful_actions=128, response_tokens=8192, public_reviews=0),
        mh_caps=dict(rewind_tokens=2048, proposal_tokens=12288, proposal_multiplier=.5,
                     per_proposal_seconds=180, wall_fraction=.2, timeout_retries=2),
        method='Frozen training experience plus real MH. Memory-power avoids original-context rescoring; mixed-target preserves the previous formula; guide is only a compute control.',
        evaluation='Eight development tasks selected from previous failures and successes. Same task, host, seed, protocol, token and time caps across arms. MH targets differ explicitly: memory_mh=pm^1.5, mixed_mh=p0*pm^0.5, guide=pm. No held-out claim.',
        hidden_verifier_used_online=False,
        finishing_reserve='Stop new MH proposals at 8192 remaining total tokens; in-flight proposals may still finish. Actor and proposals share the same hard total cap.')
    save(manifest)
    return manifest


async def probe_cell(cell):
    from harbor.models.job.config import JobConfig
    spec = JobConfig.model_validate_json(Path(cell['config']).read_text()).agents[0]
    agent = PracticalExperienceMH(logs_dir=ROOT/'artifacts'/f"v82_probe_{cell['host']}_{cell['arm']}",
        model_name=spec.model_name, **spec.kwargs)
    guide = '\n<terminal_experience>Inspect observed errors before repairing.</terminal_experience>\n'
    agent._llm.configure_experience(guide, agent._fixed_alpha, agent._experience_beta)
    states = []
    try:
        assert agent._mcmc_steps == (0 if cell['arm'] == 'guide' else 1)
        for index in range(2):
            response = await agent._llm.continue_action_response(
                prompt='Return JSON with commands=[] and task_complete=false.'+guide,
                message_history=[], prefix_token_ids=[], prefix_proposal_logprobs=[],
                prefix_base_logprobs=[], prefix_target_logprobs=[], max_new_tokens=32,
                sampling_temperature=1., seed=202610820+index)
            scores = response.extra['experience_scores']
            assert scores['original_score_requested'] == (cell['arm'] == 'mixed_mh')
            q = response.extra['dual_logprobs']['proposal_logprobs']
            if cell['arm'] != 'mixed_mh':
                assert all(abs(p-agent._fixed_alpha*v)<1e-8 for p,v in zip(response.extra['target_logprobs'], q, strict=True))
            states.append(ExactPolicyState([], [], PartialPolicyTurn('probe',
                response.completion_token_ids, response.extra['dual_logprobs']['base_logprobs'],
                q, index, response.extra['target_logprobs'])))
        assert agent.returned_budget.used == sum(len(s.partial.token_ids) for s in states)
        scores = [agent._exact_scores(s) for s in states]
        ratio = log_mh_ratio(agent._fixed_alpha, scores[0][0], scores[1][0],
                             scores[0][1], scores[1][1], .5, .5)
        assert math.isfinite(ratio)
        return dict(host=cell['host'], arm=cell['arm'], actor_tokens=agent.returned_budget.used,
            mcmc_steps=agent._mcmc_steps, target=agent._sampling_target(), native_log_mh_ratio=ratio,
            original_score_requested=cell['arm'] == 'mixed_mh', compute=agent._llm.sampling_compute)
    finally:
        await agent._llm._client.aclose()


async def probe(manifest):
    # Two small calls per arm. Real VM fork/acceptance counts come from the jobs.
    checks = []
    for arm in ARMS:
        checks.extend(await asyncio.gather(*(probe_cell(c) for c in manifest['cells'] if c['arm'] == arm)))
    return dict(passed=True, at=datetime.now(timezone.utc).isoformat(), checks=checks,
                scope='native probabilities, target alignment and MH ratio; not a live VM fork or accuracy test')


def status(manifest=None):
    manifest = manifest or json.loads(MANIFEST.read_text())
    rows = []
    activity = {a: Counter() for a in ARMS}
    for cell in manifest['cells']:
        for path in Path(cell['job']).glob('*/result.json'):
            row = result_metadata(path)
            row.update(arm=cell['arm'], host=cell['host'], seed=cell['seed'])
            rows.append(row)
        wanted = ('exact_token_proposal', 'exact_token_proposal_failed',
                  'exact_token_proposal_budget_skip', 'exact_token_mcmc_deferred')
        for path in Path(cell['job']).glob('*/agent/cumulative_mcmc_events.jsonl'):
            for line in path.open():
                if not any(f'"event": "{name}"' in line for name in wanted):
                    continue
                event = json.loads(line)
                counts = activity[cell['arm']]
                if event['event'] == 'exact_token_proposal':
                    counts['scored_proposals'] += 1
                    counts['accepted'] += int(event['accepted'])
                elif event['event'] == 'exact_token_proposal_failed':
                    counts[event['outcome']] += 1
                elif event['event'] == 'exact_token_proposal_budget_skip':
                    counts['proposal_budget_skips'] += 1
                else:
                    counts[event['reason']] += 1
    latest = {}
    for row in rows:
        key = (row['arm'], row['task'])
        if key not in latest or (row['finished_at'] or '') > (latest[key]['finished_at'] or ''):
            latest[key] = row
    by_arm = {a: [r for r in latest.values() if r['arm'] == a] for a in ARMS}
    scored = {a: {r['task']: r for r in group if r['exception'] is None and r['reward'] is not None}
              for a, group in by_arm.items()}
    shared = sorted(set.intersection(*(set(group) for group in scored.values())))
    report = dict(at=datetime.now(timezone.utc).isoformat(), status=manifest['status'],
        total=manifest['total_trials'], completed=len(latest),
        arms={a: summarize(r) for a, r in by_arm.items()}, all_attempt_costs=summarize(rows),
        errors=dict(Counter((r['exception'] or {}).get('exception_type') for r in rows if r['exception'])),
        matched_scored_tasks=shared,
        matched={a:compare([scored['guide'][t] for t in shared], [scored[a][t] for t in shared]) for a in ARMS if a != 'guide'},
        mh_activity={a:dict(c) for a,c in activity.items()},
        cells=[dict(host=c['host'], arm=c['arm'], status=c['status'], alive=alive(c['pid']),
                    completed=len(list(Path(c['job']).glob('*/result.json')))) for c in manifest['cells']],
        task_results=list(latest.values()), evaluation=manifest['evaluation'])
    temp = RESULTS.with_suffix('.tmp')
    temp.write_text(json.dumps(report, indent=2)+'\n')
    temp.replace(RESULTS)
    return {k:report[k] for k in ('at', 'status', 'completed', 'total', 'arms', 'mh_activity', 'cells')}


def suspend_previous_queue():
    old = json.loads(OLD_MANIFEST.read_text())
    scheduler = old.get('scheduler_pid')
    if alive(scheduler, b'scripts.run_tb21_v81_practical'):
        os.kill(scheduler, signal.SIGTERM)
    workers = []
    for cell in old['cells']:
        if not alive(cell.get('pid')):
            continue
        active = [str(p) for p in Path(cell['job']).iterdir()
                  if p.is_dir() and (p/'config.json').exists() and not (p/'result.json').exists()]
        workers.append(dict(host=cell['host'], pid=cell['pid'], job=cell['job'],
                            current_trials=active, status='draining_current_trial'))
    old.update(status='draining_for_v82_experience_mh', scheduler_pid=None,
               previous_scheduler_pid=scheduler, replacement_manifest=str(MANIFEST))
    OLD_MANIFEST.write_text(json.dumps(old, indent=2)+'\n')
    return workers


def drain_step(manifest):
    for worker in manifest.get('old_workers', []):
        if not alive(worker['pid']):
            worker['status'] = 'stopped'
        elif not worker.get('stop_requested_at') and all((Path(p)/'result.json').exists() for p in worker['current_trials']):
            os.kill(worker['pid'], signal.SIGINT)
            worker.update(status='stopping_at_trial_boundary', stop_requested_at=datetime.now(timezone.utc).isoformat())
    old = json.loads(OLD_MANIFEST.read_text())
    for cell in old['cells']:
        worker = next((w for w in manifest.get('old_workers', []) if w['pid'] == cell['pid']), None)
        if worker and worker['status'] == 'stopped':
            cell['status'] = 'superseded_after_current_trial'
    old['status'] = ('superseded_by_v82_experience_mh' if all(w['status'] == 'stopped' for w in manifest.get('old_workers', []))
                     else 'draining_for_v82_experience_mh')
    OLD_MANIFEST.write_text(json.dumps(old, indent=2)+'\n')


def schedule():
    manifest = json.loads(MANIFEST.read_text())
    while True:
        drain_step(manifest)
        for cell in manifest['cells']:
            if cell['status'] == 'running' and not alive(cell['pid']):
                n = len(list(Path(cell['job']).glob('*/result.json')))
                cell['status'] = 'finished' if n >= cell['expected_tasks'] else 'stopped_incomplete'
            active = sum(c['host'] == cell['host'] and alive(c.get('pid')) for c in manifest['cells']+manifest.get('old_workers', []))
            if cell['status'] != 'prepared' or active >= manifest['concurrency_per_host']:
                continue
            if Path(cell['job']).exists():
                raise RuntimeError(f"Duplicate job: {cell['job']}")
            with Path(cell['log']).open('ab') as stream:
                proc = subprocess.Popen(['bash', str(RUNNER), '--config-plan', cell['config'], '--run'],
                    cwd=ROOT, env=dict(os.environ, V78_SOURCE_SNAPSHOT=str(SOURCE)),
                    stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                    start_new_session=True)
            cell.update(status='running', pid=proc.pid, launched_at=datetime.now(timezone.utc).isoformat())
            save(manifest)
            print(json.dumps({k:cell[k] for k in ('arm','host','pid')}), flush=True)
        manifest['updated_at'] = datetime.now(timezone.utc).isoformat()
        done = all(c['status'] in ('finished', 'stopped_incomplete') for c in manifest['cells'])
        manifest['status'] = ('finished' if all(c['status'] == 'finished' for c in manifest['cells'])
                              else 'finished_with_incomplete_cells') if done else (
                                  'running' if any(c['status'] == 'running' for c in manifest['cells'])
                                  else 'waiting_for_current_v81_trials')
        save(manifest)
        status(manifest)
        if done:
            return
        time.sleep(30)


def launch():
    manifest = prepare()
    if alive(manifest.get('scheduler_pid'), b'scripts.run_tb21_v82_experience_mh') or manifest['status'].startswith('finished'):
        return dict(status=manifest['status'], reused=True)
    old = json.loads((ROOT/'artifacts/v80_guide_full89_launch_20261008.json').read_text())
    assert not any(alive(c.get('pid')) for c in old['cells']), 'Full v80 workers are still active'
    if not manifest.get('preflight', {}).get('passed'):
        manifest['preflight'] = asyncio.run(probe(manifest))
        save(manifest)
    if 'old_workers' not in manifest:
        manifest['old_workers'] = suspend_previous_queue()
        save(manifest)
    log = ROOT/'logs/v82_experience_mh_scheduler_20261009.log'
    with log.open('ab') as stream:
        proc = subprocess.Popen([sys.executable, '-m', 'scripts.run_tb21_v82_experience_mh', '--schedule'],
            cwd=ROOT, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
            start_new_session=True)
    manifest.update(scheduler_pid=proc.pid, scheduler_log=str(log), status='launching')
    save(manifest)
    return dict(manifest=str(MANIFEST), scheduler_pid=proc.pid, total_trials=24, hosts=manifest['hosts'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--launch', action='store_true')
    parser.add_argument('--schedule', action='store_true')
    parser.add_argument('--status', action='store_true')
    args = parser.parse_args()
    if args.schedule:
        schedule()
    elif args.launch:
        print(json.dumps(launch()))
    elif args.status:
        print(json.dumps(status()))
    else:
        m = prepare()
        print(json.dumps(dict(manifest=str(MANIFEST), total_trials=m['total_trials'], status=m['status'])))
