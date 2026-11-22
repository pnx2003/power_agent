"""Continue the frozen v80 guide policy across all 89 tasks, reusing its pilot."""

import argparse
import asyncio
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from harbor.models.job.config import JobConfig

from power_agent.efficient_experience_power import EfficientExperiencePower
from scripts.analyze_v68_results import result_metadata
from scripts.audit_v79_efficiency import summarize
from scripts.run_tb21_v79_sampling import ROOT, RUNNER, alive


PILOT = ROOT/'artifacts/v80_efficiency_launch_20261008.json'
MANIFEST = ROOT/'artifacts/v80_guide_full89_launch_20261008.json'
RESULTS = ROOT/'artifacts/v80_guide_full89_current_results_20261008.json'


def save(manifest):
    temp = MANIFEST.with_suffix('.tmp')
    temp.write_text(json.dumps(manifest, indent=2)+'\n')
    temp.replace(MANIFEST)


def split_remaining(tasks, reused):
    remaining = sorted(set(tasks)-set(reused))
    return [remaining[index::4] for index in range(4)]


def prepare():
    if MANIFEST.exists():
        return json.loads(MANIFEST.read_text())
    pilot = json.loads(PILOT.read_text())
    reused_cells = [c for c in pilot['cells'] if c['arm'] == 'guide']
    reused = [t for c in reused_cells for t in c['tasks']]
    tasks = sorted(p.parent.name for p in Path('/cpfs01/pnx/terminal-bench-2-1/tasks').glob('*/instruction.md'))
    groups = split_remaining(tasks, reused)
    assert len(tasks) == 89 and len(set(reused)) == len(reused) == 8
    assert sorted(reused+[t for group in groups for t in group]) == tasks
    source = Path(pilot['source_snapshot'])
    memory = json.loads((source/'compiled_training_experience.json').read_text())
    assert set(tasks) <= {r['task'] for r in memory['records']}
    cells = []
    for index, group in enumerate(groups):
        host = (145, 152)[index % 2]
        previous = next(c for c in reused_cells if c['host'] == host)
        config = json.loads(Path(previous['config']).read_text())
        name = f'tb21-v80-guide-full89-remote{host}-shard{index}-20261008'
        config['job_name'] = name
        config['datasets'][0]['task_names'] = group
        config['agents'][0]['concurrency_group'] = name
        spec = config['agents'][0]
        assert spec['kwargs']['diagnostic_arm'] == 'guide'
        assert spec['kwargs']['public_review_limit'] == 0
        JobConfig.model_validate(config)
        config_path = ROOT/'artifacts'/f'{name}.json'
        config_path.write_text(json.dumps(config, indent=2)+'\n')
        cells.append(dict(host=host, seed=previous['seed'], arm='guide',
            tasks=group, config=str(config_path), job=str(ROOT/'jobs'/name),
            log=str(ROOT/'logs'/f'{name}.log'), source_snapshot=str(source),
            expected_tasks=len(group), status='prepared', pid=None))
    manifest = dict(created_at=datetime.now(timezone.utc).isoformat(), status='prepared',
        method='frozen_experience_guide_without_MH', total_trials=89, new_trials=81,
        reused_trials=8, pilot_manifest=str(PILOT), reused_cells=reused_cells,
        source_snapshot=str(source), cells=cells, full_tasks=tasks,
        hosts=[145, 152], concurrency_per_host=2,
        shared_caps=pilot['shared_caps'],
        evaluation='One attempt per task, split over two hosts; pilot outcomes reused. Development full-suite evaluation; historical baseline comparison is not a new randomized control.',
        effective_mcmc_steps=0, extra_original_context_scoring=False,
        post_action_snapshots=False, hidden_verifier_used_online=False)
    save(manifest)
    return manifest


async def probe(manifest):
    checks = []
    for host in manifest['hosts']:
        cell = next(c for c in manifest['cells'] if c['host'] == host)
        spec = JobConfig.model_validate_json(Path(cell['config']).read_text()).agents[0]
        agent = EfficientExperiencePower(logs_dir=ROOT/'artifacts'/f'v80_full_guide_probe_{host}',
            model_name=spec.model_name, **spec.kwargs)
        assert agent._mcmc_steps == 0
        guide = '\n<terminal_experience>Inspect errors before repairing.</terminal_experience>\n'
        agent._llm.configure_experience(guide, 1., 1.)
        try:
            response = await agent._llm.continue_action_response(
                prompt='Return JSON with commands=[] and task_complete=false.'+guide,
                message_history=[], prefix_token_ids=[], prefix_proposal_logprobs=[],
                prefix_base_logprobs=[], prefix_target_logprobs=[], max_new_tokens=32,
                sampling_temperature=1., seed=202610800)
            scores = response.extra['experience_scores']
            assert not scores['original_score_requested']
            assert agent.returned_budget.used == len(response.completion_token_ids)
            checks.append(dict(host=host, tokens=agent.returned_budget.used,
                               mcmc_steps=agent._mcmc_steps, compute=agent._llm.sampling_compute))
        finally:
            await agent._llm._client.aclose()
    return dict(passed=True, at=datetime.now(timezone.utc).isoformat(), checks=checks,
                scope='endpoint availability and guide-only budget/scoring check')


def status(manifest=None):
    manifest = manifest or json.loads(MANIFEST.read_text())
    attempts = []
    for cell in manifest['reused_cells']+manifest['cells']:
        for path in Path(cell['job']).glob('*/result.json'):
            row = result_metadata(path)
            row.update(host=cell['host'], seed=cell['seed'])
            attempts.append(row)
    latest = {}
    for row in attempts:
        previous = latest.get(row['task'])
        if previous is None or (row['finished_at'] or '') > (previous['finished_at'] or ''):
            latest[row['task']] = row
    report = dict(at=datetime.now(timezone.utc).isoformat(), status=manifest['status'],
        total=89, completed=len(latest), passed=sum(r['reward'] == 1 and r['exception'] is None for r in latest.values()),
        reused=8, new_completed=len(latest)-8, all_attempt_costs=summarize(attempts),
        cache_tokens=sum(r['n_cache_tokens'] for r in attempts),
        errors=dict(Counter((r['exception'] or {}).get('exception_type') for r in attempts if r['exception'])),
        cells=[dict(host=c['host'], status=c['status'], alive=alive(c['pid']),
                    completed=len(list(Path(c['job']).glob('*/result.json')))) for c in manifest['cells']],
        task_results=list(latest.values()))
    temp = RESULTS.with_suffix('.tmp')
    temp.write_text(json.dumps(report, indent=2)+'\n')
    temp.replace(RESULTS)
    return {k: report[k] for k in ('at', 'status', 'completed', 'passed', 'total', 'cells')}


def schedule():
    manifest = json.loads(MANIFEST.read_text())
    while True:
        for cell in manifest['cells']:
            if cell['status'] == 'running' and not alive(cell['pid']):
                count = len(list(Path(cell['job']).glob('*/result.json')))
                cell['status'] = 'finished' if count >= cell['expected_tasks'] else 'stopped_incomplete'
            active = sum(c['host'] == cell['host'] and alive(c['pid']) for c in manifest['cells'])
            if cell['status'] != 'prepared' or active >= manifest['concurrency_per_host']:
                continue
            if Path(cell['job']).exists():
                raise RuntimeError(f"Refusing duplicate job: {cell['job']}")
            with Path(cell['log']).open('ab') as stream:
                proc = subprocess.Popen(['bash', str(RUNNER), '--config-plan', cell['config'], '--run'],
                    cwd=ROOT, env=dict(os.environ, V78_SOURCE_SNAPSHOT=cell['source_snapshot']),
                    stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                    start_new_session=True)
            cell.update(status='running', pid=proc.pid, launched_at=datetime.now(timezone.utc).isoformat())
            save(manifest)
            print(json.dumps(dict(host=cell['host'], pid=proc.pid, tasks=cell['expected_tasks'])), flush=True)
        manifest['updated_at'] = datetime.now(timezone.utc).isoformat()
        if all(c['status'] in ('finished', 'stopped_incomplete') for c in manifest['cells']):
            manifest['status'] = ('finished' if all(c['status'] == 'finished' for c in manifest['cells'])
                                  else 'finished_with_incomplete_cells')
            save(manifest)
            status(manifest)
            return
        manifest['status'] = 'running'
        save(manifest)
        status(manifest)
        time.sleep(30)


def launch():
    manifest = prepare()
    if alive(manifest.get('scheduler_pid'), b'scripts.run_tb21_v80_guide_full89'):
        return dict(status=manifest['status'], reused=True, scheduler_pid=manifest['scheduler_pid'])
    if manifest['status'].startswith('finished'):
        return dict(status=manifest['status'], reused=True)
    if not manifest.get('preflight', {}).get('passed'):
        manifest['preflight'] = asyncio.run(probe(manifest))
        save(manifest)
    # The finished pilot and suspended v79 queue leave both hosts available.
    for path in (PILOT, ROOT/'artifacts/v79_sampling_full89_launch_20261007.json'):
        old = json.loads(path.read_text())
        assert not any(alive(c.get('pid')) for c in old['cells']), 'Previous workers still active'
    log = ROOT/'logs/v80_guide_full89_scheduler_20261008.log'
    with log.open('ab') as stream:
        proc = subprocess.Popen([sys.executable, '-m', 'scripts.run_tb21_v80_guide_full89', '--schedule'],
            cwd=ROOT, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
            start_new_session=True)
    manifest.update(scheduler_pid=proc.pid, scheduler_log=str(log), status='launching')
    save(manifest)
    return dict(manifest=str(MANIFEST), total=89, reused=8, new=81, scheduler_pid=proc.pid)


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
        manifest = prepare()
        print(json.dumps(dict(manifest=str(MANIFEST), total=89, new=81, status=manifest['status'])))
