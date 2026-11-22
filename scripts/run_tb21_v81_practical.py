"""Matched development pilot for repaired action accounting and conditional lessons."""

import argparse
import asyncio
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from power_agent.diagnostic_experience_power import _json_call
from power_agent.power_review import REVIEW_SYSTEM, validate_review
from power_agent.practical_experience_agent import PracticalExperienceAgent
from scripts.analyze_v68_results import result_metadata
from scripts.audit_v79_efficiency import compare, summarize
from scripts.run_tb21_v79_sampling import ROOT, RUNNER, alive
from scripts.run_tb21_v80_efficiency import build_config as build_v80


SOURCE = ROOT/'artifacts/v81_practical_source_20261009'
MANIFEST = ROOT/'artifacts/v81_practical_launch_20261009.json'
RESULTS = ROOT/'artifacts/v81_practical_results_20261009.json'
ARMS = ('plain', 'adaptive')
TASKS_BY_HOST = {
    145: ['compile-compcert', 'rstan-to-pystan', 'sqlite-db-truncate',
          'polyglot-c-py', 'build-pmars', 'nginx-request-logging'],
    152: ['financial-document-processor', 'largest-eigenval', 'large-scale-text-editing',
          'llm-inference-batching-scheduler', 'sqlite-with-gcov', 'portfolio-optimization'],
}


def build_config(arm, memory, host):
    if arm not in ARMS:
        raise ValueError('unknown pilot arm')
    seed = 202610790+(host == 152)
    config = build_v80('base', memory, host, seed, TASKS_BY_HOST[host])
    name = f'tb21-v81-{arm}-remote{host}-pilot12-20261009'
    config.job_name = name
    spec = config.agents[0]
    spec.name = f'v81-{arm}'
    spec.import_path = 'power_agent.practical_experience_agent:PracticalExperienceAgent'
    spec.concurrency_group = name
    spec.kwargs.update(diagnostic_arm='feedback', adaptive_experience=arm == 'adaptive',
        meaningful_action_limit=128, finish_warning_tokens=8192,
        max_turns=1000000, public_review_limit=1)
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
                         meaningful_actions=128, response_tokens=8192, public_reviews=1),
        method='single live policy; no MH or extra original-context scoring; conditional lessons optional',
        evaluation='Development tasks selected using previous failures. Same task, host, seed and caps in both repaired arms. This control isolates conditional lessons; historical v80 comparisons do not isolate individual repairs. No held-out generalization claim.',
        hidden_verifier_used_online=False,
        finishing_warning='Prompt guidance at 8192 remaining tokens; no hard reservation')
    save(manifest)
    return manifest


async def probe_cell(cell):
    from harbor.models.job.config import JobConfig
    spec = JobConfig.model_validate_json(Path(cell['config']).read_text()).agents[0]
    agent = PracticalExperienceAgent(logs_dir=ROOT/'artifacts'/f"v81_probe_{cell['host']}_{cell['arm']}",
        model_name=spec.model_name, **spec.kwargs)
    try:
        assert agent._mcmc_steps == 0 and agent.public_review_limit == 1
        agent._llm.configure_experience('', 1., 1.)
        response = await agent._llm.continue_action_response(
            prompt='Return JSON with commands=[] and task_complete=false.',
            message_history=[], prefix_token_ids=[], prefix_proposal_logprobs=[],
            prefix_base_logprobs=[], prefix_target_logprobs=[], max_new_tokens=32,
            sampling_temperature=1., seed=202610810)
        assert agent.returned_budget.used == len(response.completion_token_ids)
        assert not response.extra['experience_scores']['original_score_requested']
        task = 'Write the integer 2 to /app/answer.txt.'
        evidence = dict(candidate_id='synthetic', declared_complete=True, total_turns=1,
            action_ledger=[dict(step=1, commands='echo 3 > /app/answer.txt; cat /app/answer.txt', output='3')],
            detailed_steps=[dict(step=1, commands='echo 3 > /app/answer.txt; cat /app/answer.txt', output='3')])
        review, usage = await _json_call(agent._llm, REVIEW_SYSTEM,
            dict(task=task, candidate=evidence, semantic_contract={}),
            seed=202610810, timeout=120, max_tokens=1024)
        review = validate_review(review, task, evidence)
        assert review['status'] == 'needs_work'
        assert any(f.get('requirement_quote_verified') for f in review['findings'])
        agent.returned_budget.charge(int(usage.get('completion_tokens', 0)))
        return dict(host=cell['host'], arm=cell['arm'], actor_tokens=len(response.completion_token_ids),
            review_tokens=usage.get('completion_tokens', 0), combined_tokens=agent.returned_budget.used,
            mcmc_steps=agent._mcmc_steps, compute=agent._llm.sampling_compute,
            review_status=review['status'])
    finally:
        await agent._llm._client.aclose()


async def probe(manifest):
    checks = await asyncio.gather(*(probe_cell(c) for c in manifest['cells']))
    return dict(passed=True, at=datetime.now(timezone.utc).isoformat(), checks=checks,
                scope='native actor and quote-grounded public reviewer availability; no accuracy claim')


def status(manifest=None):
    manifest = manifest or json.loads(MANIFEST.read_text())
    rows = []
    for cell in manifest['cells']:
        for path in Path(cell['job']).glob('*/result.json'):
            row = result_metadata(path)
            row.update(arm=cell['arm'], host=cell['host'], seed=cell['seed'])
            rows.append(row)
    latest = {}
    for row in rows:
        key = (row['arm'], row['task'])
        if key not in latest or (row['finished_at'] or '') > (latest[key]['finished_at'] or ''):
            latest[key] = row
    by_arm = {a: [r for r in latest.values() if r['arm'] == a] for a in ARMS}
    scored = {a: {r['task']: r for r in group if r['exception'] is None and r['reward'] is not None}
              for a, group in by_arm.items()}
    shared = sorted(set(scored['plain']) & set(scored['adaptive']))
    report = dict(at=datetime.now(timezone.utc).isoformat(), status=manifest['status'],
        total=manifest['total_trials'], completed=len(latest),
        arms={a: summarize(r) for a, r in by_arm.items()}, all_attempt_costs=summarize(rows),
        errors=dict(Counter((r['exception'] or {}).get('exception_type') for r in rows if r['exception'])),
        matched_scored_tasks=shared,
        matched=compare([scored['plain'][t] for t in shared], [scored['adaptive'][t] for t in shared]),
        cells=[dict(host=c['host'], arm=c['arm'], status=c['status'], alive=alive(c['pid']),
                    completed=len(list(Path(c['job']).glob('*/result.json')))) for c in manifest['cells']],
        task_results=list(latest.values()), evaluation=manifest['evaluation'])
    temp = RESULTS.with_suffix('.tmp')
    temp.write_text(json.dumps(report, indent=2)+'\n')
    temp.replace(RESULTS)
    return {k:report[k] for k in ('at', 'status', 'completed', 'total', 'arms', 'cells')}


def schedule():
    manifest = json.loads(MANIFEST.read_text())
    while True:
        for cell in manifest['cells']:
            if cell['status'] == 'running' and not alive(cell['pid']):
                n = len(list(Path(cell['job']).glob('*/result.json')))
                cell['status'] = 'finished' if n >= cell['expected_tasks'] else 'stopped_incomplete'
            if cell['status'] != 'prepared':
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
                              else 'finished_with_incomplete_cells') if done else 'running'
        save(manifest)
        status(manifest)
        if done:
            return
        time.sleep(30)


def launch():
    manifest = prepare()
    if alive(manifest.get('scheduler_pid'), b'scripts.run_tb21_v81_practical') or manifest['status'].startswith('finished'):
        return dict(status=manifest['status'], reused=True)
    old = json.loads((ROOT/'artifacts/v80_guide_full89_launch_20261008.json').read_text())
    assert not any(alive(c.get('pid')) for c in old['cells']), 'Full v80 workers are still active'
    if not manifest.get('preflight', {}).get('passed'):
        manifest['preflight'] = asyncio.run(probe(manifest))
        save(manifest)
    log = ROOT/'logs/v81_practical_scheduler_20261009.log'
    with log.open('ab') as stream:
        proc = subprocess.Popen([sys.executable, '-m', 'scripts.run_tb21_v81_practical', '--schedule'],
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
