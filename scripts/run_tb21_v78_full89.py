"""Prepare and launch v78 on all 89 Terminal-Bench tasks, reusing the pilot."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from scripts.analyze_v68_results import result_metadata
from scripts.run_tb21_v78_diagnostics import ARMS, ROOT, TASKS, build_config


BENCH_TASKS = Path('/cpfs01/pnx/terminal-bench-2-1/tasks')
PILOT_MANIFEST = ROOT/'artifacts/v78_diagnostics_launch_20261006.json'
FULL_MANIFEST = ROOT/'artifacts/v78_full89_launch_20261006.json'
RUNNER = ROOT/'scripts/run_tb21_v78_diagnostics.sh'
FEEDBACK_SOURCE = ROOT/'artifacts/v78_feedback_replay_source_v2_20261006'
SEEDS = ((145, 202610780), (152, 202610781))


def save(manifest):
    tmp = FULL_MANIFEST.with_suffix('.tmp')
    tmp.write_text(json.dumps(manifest, indent=2)+'\n')
    tmp.replace(FULL_MANIFEST)


def ensure_feedback_source(memory_path):
    if not FEEDBACK_SOURCE.exists():
        FEEDBACK_SOURCE.mkdir(parents=True)
        for directory in ('power_agent', 'scripts'):
            shutil.copytree(ROOT/directory, FEEDBACK_SOURCE/directory,
                            ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
        shutil.copyfile(memory_path, FEEDBACK_SOURCE/'compiled_training_experience.json')
    return FEEDBACK_SOURCE


def write_config(arm, host, seed, tasks, source, name, concurrency):
    config = build_config(arm, host, seed, source/'compiled_training_experience.json', tasks=tasks)
    config.job_name = name
    config.n_concurrent_trials = concurrency
    config.agents[0].name = f'v78-{arm}-{host}'
    config.agents[0].concurrency_group = name
    config_path = ROOT/'artifacts'/f'{name}.json'
    config_path.write_text(config.model_dump_json(indent=2)+'\n')
    return config_path


def refresh_feedback_configs(manifest):
    pilot = json.loads(PILOT_MANIFEST.read_text())
    source = ensure_feedback_source(pilot['memory'])
    for cell in manifest['cells']:
        if cell['arm'] != 'feedback' or cell['pid'] is not None or Path(cell['job']).exists():
            continue
        name = Path(cell['job']).name
        config_path = write_config('feedback', cell['host'], cell['seed'],
            manifest['remainder_tasks'], source, name, cell['concurrency'])
        cell['config'] = str(config_path)
        cell['source_snapshot'] = str(source)
    save(manifest)


def prepare():
    if FULL_MANIFEST.exists():
        manifest = json.loads(FULL_MANIFEST.read_text())
        refresh_feedback_configs(manifest)
        return manifest

    pilot = json.loads(PILOT_MANIFEST.read_text())
    tasks = sorted(path.parent.name for path in BENCH_TASKS.glob('*/instruction.md'))
    if len(tasks) != 89 or not set(TASKS).issubset(tasks):
        raise RuntimeError(f'unexpected benchmark inventory: {len(tasks)} tasks')
    remaining = [task for task in tasks if task not in TASKS]
    if len(remaining) != 81:
        raise RuntimeError(f'unexpected remainder: {len(remaining)} tasks')

    cells = []
    for host, seed in SEEDS:
        for arm in ARMS:
            name = f'tb21-v78-full89-{arm}-seed{seed}-remote{host}-remaining81-c2-20261006'
            source = (ensure_feedback_source(pilot['memory']) if arm == 'feedback'
                      else Path(pilot['source_snapshot']))
            config_path = write_config(arm, host, seed, remaining, source, name, 2)
            cells.append(dict(
                arm=arm, host=host, seed=seed, config=str(config_path),
                job=str(ROOT/'jobs'/name), log=str(ROOT/'logs'/f'{name}.log'),
                pid=None, status='prepared', expected_tasks=len(remaining),
                pending_tasks=remaining, pilot_tasks_reused=TASKS,
                source_snapshot=str(source), concurrency=2))

    manifest = dict(
        created_at=datetime.now(timezone.utc).isoformat(),
        status='prepared', full_tasks=tasks, task_count=len(tasks),
        pilot_tasks=TASKS, remainder_tasks=remaining,
        arms=list(ARMS), seeds=[seed for host, seed in SEEDS],
        reused_pilot_manifest=str(PILOT_MANIFEST),
        trials_per_arm=len(tasks)*len(SEEDS),
        new_trials=len(remaining)*len(ARMS)*len(SEEDS),
        concurrency_per_arm_cell=2, cells=cells,
        feedback_requires_repaired_pilot_validation=True)
    save(manifest)
    return manifest


def launch_feedback_validation():
    manifest = prepare()
    cells = manifest.setdefault('feedback_validation', [])
    if not cells:
        source = ensure_feedback_source(json.loads(PILOT_MANIFEST.read_text())['memory'])
        for host, seed in SEEDS:
            name = f'tb21-v78-feedback-promptreplay-v2-seed{seed}-remote{host}-pilot8-20261006'
            config_path = write_config('feedback', host, seed, TASKS, source, name, 1)
            cells.append(dict(arm='feedback', host=host, seed=seed,
                config=str(config_path), job=str(ROOT/'jobs'/name),
                log=str(ROOT/'logs'/f'{name}.log'), pid=None, status='prepared',
                expected_tasks=len(TASKS), pending_tasks=TASKS,
                source_snapshot=str(source), validation_run=True, concurrency=1))
        save(manifest)

    launched = []
    for cell in cells:
        if cell['pid'] is not None:
            continue
        if Path(cell['job']).exists():
            raise RuntimeError(f'job directory already exists; refusing duplicate: {cell["job"]}')
        Path(cell['log']).parent.mkdir(parents=True, exist_ok=True)
        with Path(cell['log']).open('ab') as stream:
            process = subprocess.Popen(
                ['bash', str(RUNNER), '--config-plan', cell['config'], '--run'],
                cwd=ROOT,
                env=dict(os.environ, V78_SOURCE_SNAPSHOT=cell['source_snapshot']),
                stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                start_new_session=True)
        cell['pid'] = process.pid
        cell['status'] = 'launched'
        cell['launched_at'] = datetime.now(timezone.utc).isoformat()
        launched.append(dict(host=cell['host'], seed=cell['seed'], pid=process.pid))
        save(manifest)
    print(json.dumps(dict(manifest=str(FULL_MANIFEST), feedback_validation=launched), indent=2))


def process_alive(pid):
    path = Path(f'/proc/{pid}/cmdline') if pid else None
    if not path or not path.exists():
        return False
    command = path.read_bytes()
    return b'scripts.run_tb21_v78_diagnostics' in command


def validation_progress(cell):
    latest = {}
    for path in Path(cell['job']).glob('*/result.json'):
        row = result_metadata(path)
        previous = latest.get(row['task'])
        if previous is None or (row['finished_at'] or '') > (previous['finished_at'] or ''):
            latest[row['task']] = row
    valid = [task for task, row in latest.items()
             if row['reward'] is not None and row['exception'] is None]
    missing = [task for task in TASKS if task not in valid]
    return dict(valid=len(valid), missing=missing, alive=process_alive(cell['pid']))


def monitor_feedback_validation():
    manifest = prepare()
    cells = manifest.get('feedback_validation', [])
    if len(cells) != 2:
        raise RuntimeError('feedback validation cells are not prepared')
    while True:
        progress = [validation_progress(cell) for cell in cells]
        for cell, state in zip(cells, progress):
            cell['progress'] = state
        if all(state['valid'] == len(TASKS) and not state['alive'] for state in progress):
            manifest['feedback_validation_status'] = 'passed'
            manifest['feedback_validation_finished_at'] = datetime.now(timezone.utc).isoformat()
            save(manifest)
            launch(['feedback'])
            manifest = json.loads(FULL_MANIFEST.read_text())
            manifest['feedback_validation_status'] = 'passed_feedback_full_launched'
            save(manifest)
            from scripts.check_v78_diagnostics import check
            check()
            return
        failed = [i for i, state in enumerate(progress)
                  if not state['alive'] and state['valid'] < len(TASKS)]
        if failed:
            manifest['feedback_validation_status'] = 'failed'
            manifest['feedback_validation_finished_at'] = datetime.now(timezone.utc).isoformat()
            manifest['feedback_validation_missing'] = {
                str(cells[i]['seed']): progress[i]['missing'] for i in failed}
            save(manifest)
            return
        manifest['feedback_validation_status'] = 'running'
        manifest['updated_at'] = datetime.now(timezone.utc).isoformat()
        save(manifest)
        time.sleep(60)


def start_feedback_monitor():
    manifest = prepare()
    existing = manifest.get('feedback_monitor_pid')
    if process_alive(existing):
        print(json.dumps(dict(manifest=str(FULL_MANIFEST), monitor_pid=existing, reused=True)))
        return
    log = ROOT/'logs/v78_full89_feedback_queue_20261006.log'
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open('ab') as stream:
        process = subprocess.Popen(
            [sys.executable, '-m', 'scripts.run_tb21_v78_full89', '--monitor-feedback-validation'],
            cwd=ROOT, env=os.environ.copy(), stdin=subprocess.DEVNULL,
            stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
    manifest['feedback_monitor_pid'] = process.pid
    manifest['feedback_monitor_log'] = str(log)
    manifest['feedback_validation_status'] = 'running'
    save(manifest)
    print(json.dumps(dict(manifest=str(FULL_MANIFEST), monitor_pid=process.pid, log=str(log))))


def launch(arms):
    manifest = prepare()
    launched = []
    for cell in manifest['cells']:
        if cell['arm'] not in arms or cell['pid'] is not None:
            continue
        job_path = Path(cell['job'])
        if job_path.exists():
            raise RuntimeError(f'job directory already exists; refusing duplicate: {job_path}')
        Path(cell['log']).parent.mkdir(parents=True, exist_ok=True)
        with Path(cell['log']).open('ab') as stream:
            process = subprocess.Popen(
                ['bash', str(RUNNER), '--config-plan', cell['config'], '--run'],
                cwd=ROOT,
                env=dict(os.environ, V78_SOURCE_SNAPSHOT=cell['source_snapshot']),
                stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                start_new_session=True)
        cell['pid'] = process.pid
        cell['status'] = 'launched'
        cell['launched_at'] = datetime.now(timezone.utc).isoformat()
        launched.append(dict(arm=cell['arm'], host=cell['host'], seed=cell['seed'], pid=process.pid))
        save(manifest)

    manifest['status'] = 'launched' if any(cell['pid'] for cell in manifest['cells']) else 'prepared'
    manifest['updated_at'] = datetime.now(timezone.utc).isoformat()
    save(manifest)
    print(json.dumps(dict(manifest=str(FULL_MANIFEST), launched=launched,
                          already_started=sum(cell['pid'] is not None for cell in manifest['cells'])),
                     indent=2))


def status():
    manifest = prepare()
    rows = []
    for cell in manifest['cells']+manifest.get('feedback_validation', []):
        result_path = Path(cell['job'])/'result.json'
        stats = {}
        if result_path.exists():
            stats = json.loads(result_path.read_text()).get('stats', {})
        proc_path = Path(f"/proc/{cell['pid']}/cmdline") if cell['pid'] else None
        alive = bool(proc_path and proc_path.exists())
        rows.append(dict(arm=cell['arm'], host=cell['host'], seed=cell['seed'],
            pid=cell['pid'], process_alive=alive,
            completed=stats.get('n_completed_trials', 0),
            errored=stats.get('n_errored_trials', 0),
            running=stats.get('n_running_trials', 0),
            pending=stats.get('n_pending_trials', cell['expected_tasks'])))
    print(json.dumps(dict(manifest=str(FULL_MANIFEST), status=manifest['status'], cells=rows), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--launch', action='store_true')
    parser.add_argument('--launch-feedback-validation', action='store_true')
    parser.add_argument('--start-feedback-monitor', action='store_true')
    parser.add_argument('--monitor-feedback-validation', action='store_true')
    parser.add_argument('--status', action='store_true')
    parser.add_argument('--arms', nargs='+', choices=ARMS, default=['base', 'guide', 'mh'])
    args = parser.parse_args()
    if args.launch:
        launch(args.arms)
    elif args.launch_feedback_validation:
        launch_feedback_validation()
    elif args.start_feedback_monitor:
        start_feedback_monitor()
    elif args.monitor_feedback_validation:
        monitor_feedback_validation()
    elif args.status:
        status()
    else:
        manifest = prepare()
        print(json.dumps(dict(manifest=str(FULL_MANIFEST), task_count=manifest['task_count'],
            pilot_tasks_reused=len(manifest['pilot_tasks']), remainder=len(manifest['remainder_tasks']),
            new_trials=manifest['new_trials'], cells=len(manifest['cells'])), indent=2))


if __name__ == '__main__':
    main()
