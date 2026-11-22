"""Queue all three frozen v82 arms over 89 tasks after the development pilot."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from harbor.models.job.config import JobConfig
from scripts.analyze_v68_results import result_metadata
from scripts.audit_v79_efficiency import compare, summarize
from scripts.run_tb21_v79_sampling import ROOT, RUNNER, alive


PILOT = ROOT/'artifacts/v82_experience_mh_launch_20261009.json'
MANIFEST = ROOT/'artifacts/v82_full89_launch_20261009.json'
RESULTS = ROOT/'artifacts/v82_full89_results_20261009.json'
TASK_ROOT = Path('/cpfs01/pnx/terminal-bench-2-1/tasks')
ARMS = ('memory_mh', 'mixed_mh', 'guide')


def save(manifest):
    temp = MANIFEST.with_suffix('.tmp')
    temp.write_text(json.dumps(manifest, indent=2)+'\n')
    temp.replace(MANIFEST)


def task_shards(tasks, pilot_cells):
    owners = {}
    for cell in pilot_cells:
        for task in cell['tasks']:
            if task in owners:
                assert owners[task] == cell['host'], 'Pilot controls use different hosts'
            owners[task] = cell['host']
    remaining = sorted(set(tasks)-set(owners))
    assignment = {task: index % 4 for index, task in enumerate(remaining)}
    # If a pilot worker stops without a result, refill on its original host.
    assignment.update({task: (0 if host == 145 else 1) for task, host in owners.items()})
    return assignment


def configure_cells(manifest, reused_by_arm, hosts=None):
    pilot = json.loads(PILOT.read_text())
    selected_hosts = set(manifest['hosts'] if hosts is None else hosts)
    existing = {c['job']:c for c in manifest.get('cells', [])}
    cells = []
    for index in range(4):
        host = (145, 152)[index % 2]
        for arm in ARMS:
            name = f'tb21-v82-{arm}-full89-remote{host}-shard{index}-20261009'
            if host not in selected_hosts:
                cells.append(existing[str(ROOT/'jobs'/name)])
                continue
            tasks = [t for t in manifest['full_tasks']
                     if manifest['task_shards'][t] == index and t not in reused_by_arm[arm]]
            previous = next(c for c in pilot['cells'] if c['host'] == host and c['arm'] == arm)
            config = json.loads(Path(previous['config']).read_text())
            config['job_name'] = name
            config['datasets'][0]['task_names'] = tasks
            spec = config['agents'][0]
            spec['concurrency_group'] = name
            assert spec['import_path'] == 'power_agent.practical_experience_mh:PracticalExperienceMH'
            assert spec['kwargs']['sampling_mode'] == arm
            assert spec['kwargs']['mcmc_steps'] == 1
            assert spec['kwargs']['total_token_limit'] == 65536
            assert spec['override_timeout_sec'] == 7200
            JobConfig.model_validate(config)
            path = ROOT/'artifacts'/f'{name}.json'
            path.write_text(json.dumps(config, indent=2)+'\n')
            cells.append(dict(arm=arm, host=host, seed=previous['seed'], tasks=tasks,
                expected_tasks=len(tasks), config=str(path), job=str(ROOT/'jobs'/name),
                log=str(ROOT/'logs'/f'{name}.log'), source_snapshot=manifest['source_snapshot'],
                status='prepared' if tasks else 'finished', pid=None))
    manifest['cells'] = cells


def prepare():
    if MANIFEST.exists():
        return json.loads(MANIFEST.read_text())
    pilot = json.loads(PILOT.read_text())
    assert pilot['preflight']['passed']
    tasks = sorted(p.parent.name for p in TASK_ROOT.glob('*/instruction.md'))
    assert len(tasks) == 89
    source = Path(pilot['source_snapshot'])
    memory = json.loads((source/'compiled_training_experience.json').read_text())
    assert set(tasks) <= {r['task'] for r in memory['records']}
    reserved = {a: sorted({t for c in pilot['cells'] if c['arm'] == a for t in c['tasks']}) for a in ARMS}
    manifest = dict(created_at=datetime.now(timezone.utc).isoformat(), status='queued',
        pilot_manifest=str(PILOT), source_snapshot=str(source), arms=list(ARMS),
        hosts=[145, 152], concurrency_per_host=2, full_tasks=tasks,
        task_shards=task_shards(tasks, pilot['cells']), total_trials=89*len(ARMS),
        reserved_pilot_tasks=reserved, reused_cells=pilot['cells'],
        expected_reused_trials=sum(map(len, reserved.values())),
        expected_new_trials=89*len(ARMS)-sum(map(len, reserved.values())),
        shared_caps=pilot['shared_caps'], mh_caps=pilot['mh_caps'],
        finalized=False,
        start_policy='Wait for all v82 pilot workers and queued pilot controls to finish; start automatically without approval or a score threshold.',
        evaluation='One attempt per task per arm, same host and seed across arms, frozen v82 policy and experience. Pilot outcomes reused including failures and errors. Infrastructure retry costs included separately from latest task outcomes. Development full-suite evaluation; not held-out evidence.',
        hidden_verifier_used_online=False)
    configure_cells(manifest, reserved)
    save(manifest)
    return manifest


def pilot_settled(pilot, host=None):
    cells = [c for c in pilot['cells'] if host is None or c['host'] == host]
    old = [c for c in pilot.get('old_workers', []) if host is None or c['host'] == host]
    return (all(c['status'] in ('finished', 'stopped_incomplete') for c in cells)
            and not any(alive(c.get('pid')) for c in cells+old))


def finalize(manifest, pilot, host=None):
    hosts = manifest['hosts'] if host is None else [host]
    reused = {a:set() for a in ARMS}
    for cell in pilot['cells']:
        for path in Path(cell['job']).glob('*/result.json'):
            row = result_metadata(path)
            if row['task'] in manifest['reserved_pilot_tasks'][cell['arm']]:
                reused[cell['arm']].add(row['task'])
    configure_cells(manifest, reused, hosts)
    finalized_hosts = sorted(set(manifest.get('finalized_hosts', [])) | set(hosts))
    manifest.update(reused_cells=pilot['cells'], finalized_hosts=finalized_hosts,
                    finalized=set(finalized_hosts) == set(manifest['hosts']),
                    finalized_at=datetime.now(timezone.utc).isoformat())
    if manifest['finalized']:
        manifest.update(reused_trials=sum(map(len, reused.values())),
                        new_trials=sum(c['expected_tasks'] for c in manifest['cells']))
        assert manifest['reused_trials']+manifest['new_trials'] == manifest['total_trials']
    save(manifest)


def paired(left, right):
    a = {r['task']:r for r in left if r['exception'] is None and r['reward'] is not None}
    b = {r['task']:r for r in right if r['exception'] is None and r['reward'] is not None}
    common = sorted(set(a)&set(b))
    return dict(tasks=common, **compare([a[t] for t in common], [b[t] for t in common]))


def status(manifest=None):
    manifest = manifest or json.loads(MANIFEST.read_text())
    rows = []
    activity = {a:Counter() for a in ARMS}
    wanted = ('exact_token_proposal', 'exact_token_proposal_failed', 'exact_token_proposal_budget_skip')
    refill_path = ROOT/'artifacts/v82_error_refill_20261010.json'
    refill_cells = json.loads(refill_path.read_text())['cells'] if refill_path.exists() else []
    for cell in manifest['reused_cells']+manifest['cells']+refill_cells:
        for path in Path(cell['job']).glob('*/result.json'):
            row = result_metadata(path)
            row.update(arm=cell['arm'], host=cell['host'], seed=cell['seed'])
            rows.append(row)
        for path in Path(cell['job']).glob('*/agent/cumulative_mcmc_events.jsonl'):
            with path.open() as stream:
                for line in stream:
                    if not any(f'"event": "{event}"' in line for event in wanted):
                        continue
                    event = json.loads(line)
                    counts = activity[cell['arm']]
                    if event['event'] == 'exact_token_proposal':
                        counts['scored_proposals'] += 1
                        counts['accepted'] += int(event['accepted'])
                    elif event['event'] == 'exact_token_proposal_failed':
                        counts[event['outcome']] += 1
                    else:
                        counts['budget_skips'] += 1
    latest = {}
    for row in rows:
        key = (row['arm'], row['task'])
        if key not in latest or (row['finished_at'] or '') > (latest[key]['finished_at'] or ''):
            latest[key] = row
    by_arm = {a:[r for r in latest.values() if r['arm'] == a] for a in ARMS}
    report = dict(at=datetime.now(timezone.utc).isoformat(), status=manifest['status'],
        total=manifest['total_trials'], completed=len(latest),
        reused_trials=manifest.get('reused_trials'), expected_reused_trials=manifest['expected_reused_trials'],
        new_trials=manifest.get('new_trials', manifest['expected_new_trials']),
        arms={a:summarize(group) for a,group in by_arm.items()},
        refill_cells=refill_cells, all_attempt_costs=summarize(rows), mh_activity={a:dict(c) for a,c in activity.items()},
        matched_to_guide={a:paired(by_arm['guide'], by_arm[a]) for a in ARMS if a != 'guide'},
        matched_mh=paired(by_arm['mixed_mh'], by_arm['memory_mh']),
        errors=dict(Counter((r['exception'] or {}).get('exception_type') for r in rows if r['exception'])),
        cells=[dict(arm=c['arm'], host=c['host'], status=c['status'], alive=alive(c.get('pid')),
                    completed=len(list(Path(c['job']).glob('*/result.json'))), expected=c['expected_tasks'])
               for c in manifest['cells']], task_results=list(latest.values()))
    temp = RESULTS.with_suffix('.tmp')
    temp.write_text(json.dumps(report, indent=2)+'\n')
    temp.replace(RESULTS)
    return {k:report[k] for k in ('at', 'status', 'total', 'completed', 'new_trials', 'arms', 'mh_activity', 'cells')}


def schedule():
    manifest = json.loads(MANIFEST.read_text())
    while True:
        if not manifest['finalized']:
            pilot = json.loads(PILOT.read_text())
            for host in manifest['hosts']:
                if host not in manifest.get('finalized_hosts', []) and pilot_settled(pilot, host):
                    finalize(manifest, pilot, host)
        for cell in manifest['cells']:
            if not manifest['finalized'] and cell['host'] not in manifest.get('finalized_hosts', []):
                continue
            if cell['status'] == 'running' and not alive(cell['pid']):
                count = len(list(Path(cell['job']).glob('*/result.json')))
                cell['status'] = 'finished' if count >= cell['expected_tasks'] else 'stopped_incomplete'
            active = sum(c['host'] == cell['host'] and alive(c.get('pid')) for c in manifest['cells'])
            if cell['status'] != 'prepared' or active >= manifest['concurrency_per_host']:
                continue
            if Path(cell['job']).exists():
                raise RuntimeError(f"Duplicate full-suite job: {cell['job']}")
            with Path(cell['log']).open('ab') as stream:
                process = subprocess.Popen(['bash', str(RUNNER), '--config-plan', cell['config'], '--run'],
                    cwd=ROOT, env=dict(os.environ, V78_SOURCE_SNAPSHOT=manifest['source_snapshot']),
                    stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
            cell.update(status='running', pid=process.pid, launched_at=datetime.now(timezone.utc).isoformat())
            save(manifest)
            print(json.dumps({k:cell[k] for k in ('arm', 'host', 'pid', 'expected_tasks')}), flush=True)
        done = all(c['status'] in ('finished', 'stopped_incomplete') for c in manifest['cells'])
        manifest['status'] = ('finished' if all(c['status'] == 'finished' for c in manifest['cells'])
                              else 'finished_with_incomplete_cells') if done else (
                                  'running' if any(c['status'] == 'running' for c in manifest['cells'])
                                  else 'waiting_for_v82_pilot')
        manifest['start_policy'] = 'Each host starts full-suite jobs after its own pilot cells finish; at most two workers per host.'
        manifest['updated_at'] = datetime.now(timezone.utc).isoformat()
        save(manifest)
        status(manifest)
        if done:
            return
        time.sleep(30)


def launch():
    manifest = prepare()
    if alive(manifest.get('scheduler_pid'), b'scripts.run_tb21_v82_full89') or manifest['status'].startswith('finished'):
        return dict(status=manifest['status'], reused=True, scheduler_pid=manifest.get('scheduler_pid'))
    pilot = json.loads(PILOT.read_text())
    if not pilot_settled(pilot):
        assert alive(pilot.get('scheduler_pid'), b'scripts.run_tb21_v82_experience_mh'), 'Pilot scheduler is not active'
    log = ROOT/'logs/v82_full89_scheduler_20261009.log'
    with log.open('ab') as stream:
        process = subprocess.Popen([sys.executable, '-m', 'scripts.run_tb21_v82_full89', '--schedule'],
            cwd=ROOT, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
    manifest.update(status='queued', scheduler_pid=process.pid, scheduler_log=str(log))
    save(manifest)
    return dict(manifest=str(MANIFEST), total_trials=manifest['total_trials'],
                expected_new_trials=manifest['expected_new_trials'], scheduler_pid=process.pid,
                status=manifest['status'], hosts=manifest['hosts'])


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
        print(json.dumps(dict(manifest=str(MANIFEST), status=manifest['status'], total_trials=manifest['total_trials'])))
