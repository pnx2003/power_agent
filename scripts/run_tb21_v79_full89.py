"""Queue all v79 tasks after the pilot, preserving its frozen source and results."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from scripts.run_tb21_v79_sampling import MANIFEST as PILOT, ROOT, RUNNER, alive, status


MANIFEST = ROOT/'artifacts/v79_sampling_full89_launch_20261007.json'


def save(manifest):
    temp = MANIFEST.with_suffix('.tmp')
    temp.write_text(json.dumps(manifest, indent=2)+'\n')
    temp.replace(MANIFEST)


def prepare():
    if MANIFEST.exists():
        return json.loads(MANIFEST.read_text())
    pilot = json.loads(PILOT.read_text())
    tasks = sorted(p.parent.name for p in Path('/cpfs01/pnx/terminal-bench-2-1/tasks').glob('*/instruction.md'))
    remaining = [task for task in tasks if task not in pilot['tasks']]
    assert len(tasks)==89 and len(remaining)==81
    memory = json.loads((Path(pilot['source_snapshot'])/'compiled_training_experience.json').read_text())
    assert set(tasks) <= {r['task'] for r in memory['records']}
    cells = []
    seed_order = [seed for host,seed in pilot['seeds']]
    for old in pilot['cells']:
        raw = json.loads(Path(old['config']).read_text())
        name = f"tb21-v79-full89-{old['arm']}-seed{old['seed']}-remote{old['host']}-remaining81-20261007"
        raw['job_name'] = name
        shift = seed_order.index(old['seed'])
        raw['datasets'][0]['task_names'] = remaining[shift:]+remaining[:shift]
        raw['agents'][0]['concurrency_group'] = name
        config_path = ROOT/'artifacts'/f'{name}.json'
        config_path.write_text(json.dumps(raw, indent=2)+'\n')
        cells.append(dict(arm=old['arm'], host=old['host'], seed=old['seed'],
            config=str(config_path), job=str(ROOT/'jobs'/name), log=str(ROOT/'logs'/f'{name}.log'),
            source_snapshot=old['source_snapshot'], pid=None, expected_tasks=81,
            pending_tasks=raw['datasets'][0]['task_names'], status='prepared'))
    manifest = dict(created_at=datetime.now(timezone.utc).isoformat(),
        status='queued_after_pilot', pilot_manifest=str(PILOT), source_snapshot=pilot['source_snapshot'],
        full_tasks=tasks, reused_tasks=pilot['tasks'], remainder_tasks=remaining,
        seeds=pilot['seeds'], arms=pilot['arms'], trials_per_arm=267, total_trials=801,
        reused_pilot_trials=72, new_trials=729, concurrency_per_host=pilot['concurrency_per_host'],
        agent_timeout_sec=7200, returned_token_limit=65536, max_turns=80,
        alpha=pilot['alpha'], beta=pilot['beta'], cut_law=pilot['cut_law'],
        preflight_reused='artifacts/v79_sampling_native_preflight_20261007.json', cells=cells)
    save(manifest)
    return manifest


def schedule():
    manifest = json.loads(MANIFEST.read_text())
    while True:
        pilot = json.loads(PILOT.read_text())
        pilot_alive = any(alive(c['pid']) for c in pilot['cells'])
        pilot_finished = all(c['status']=='finished' for c in pilot['cells'])
        if not pilot_finished:
            if not pilot_alive and not alive(pilot.get('scheduler_pid'), b'scripts.run_tb21_v79_sampling'):
                manifest['status'] = 'pilot_stopped_incomplete'
                save(manifest)
                print('Pilot stopped before all cells finished; remainder launch deferred.', flush=True)
                return
            manifest['status'] = 'queued_after_pilot'
            manifest['updated_at'] = datetime.now(timezone.utc).isoformat()
            save(manifest)
            time.sleep(120)
            continue
        for cell in manifest['cells']:
            if cell['status']=='running' and not alive(cell['pid']):
                finished = len(list(Path(cell['job']).glob('*/result.json')))
                cell['status'] = 'finished' if finished >= cell['expected_tasks'] else 'stopped_incomplete'
        for cell in manifest['cells']:
            if cell['status']!='prepared':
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
        manifest['status'] = 'running'
        manifest['updated_at'] = datetime.now(timezone.utc).isoformat()
        if all(c['status'] in ('finished','stopped_incomplete') for c in manifest['cells']):
            manifest['status'] = ('finished' if all(c['status']=='finished' for c in manifest['cells'])
                                  else 'finished_with_incomplete_cells')
            save(manifest)
            status()
            return
        save(manifest)
        status()
        time.sleep(120)


def launch():
    manifest = prepare()
    if alive(manifest.get('scheduler_pid'), b'scripts.run_tb21_v79_full89'):
        print(json.dumps(dict(scheduler_pid=manifest['scheduler_pid'], reused=True)))
        return
    if manifest['status'].startswith('finished'):
        print(json.dumps(dict(status=manifest['status'], reused=True)))
        return
    log = ROOT/'logs/v79_sampling_full89_scheduler_20261007.log'
    with log.open('ab') as stream:
        proc = subprocess.Popen([sys.executable, '-m', 'scripts.run_tb21_v79_full89', '--schedule'],
            cwd=ROOT, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
    manifest.update(scheduler_pid=proc.pid, scheduler_log=str(log))
    save(manifest)
    print(json.dumps(dict(manifest=str(MANIFEST), scheduler_pid=proc.pid,
        status=manifest['status'], new_trials=729, total_trials=801)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--launch', action='store_true')
    parser.add_argument('--schedule', action='store_true')
    args = parser.parse_args()
    if args.schedule:
        schedule()
    elif args.launch:
        launch()
    else:
        print(json.dumps(prepare(), indent=2))
