"""Queue the two fixed remaining public audio preparations; no model calls."""
from datetime import datetime, timezone
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path('/cpfs01/pnx/power_agent')
OUTPUT = ROOT / 'artifacts/tmax_training5_remaining_native_queue_20261011.json'
PREFIX = ROOT / 'artifacts/tmax_original_common_base_prefix_cache_20261011/public20261011.json'
WHEELS = ROOT / 'artifacts/tmax_public_base_wheel_cache_20261011/task_000000_c19dda5b/manifest.json'
INITIAL = ['training5_common_base_first', 'training5_slim_native']
PLANNED = [('task_000002_8be5378a', 'training5_audio_8be'),
           ('task_000003_2a1af405', 'training5_audio_2a1')]
LAST_ROWS = {}
PREFIX_STAGE = False


def utc():
    return datetime.now(timezone.utc).isoformat()


def rows(label):
    p = ROOT / 'artifacts' / ('tmax_training_environment_probe_' + label + '_20261011.json')
    if not p.exists():
        return []
    try:
        LAST_ROWS[label] = list(json.loads(p.read_text()).get('tasks', {}).values())
    except (OSError, json.JSONDecodeError):
        pass
    return LAST_ROWS.get(label, [])


def main():
    if OUTPUT.exists():
        raise RuntimeError('This bounded native queue already has an audit record; do not duplicate it')
    protocol = json.loads((ROOT / 'artifacts/paired_training_cohort16_initial_head_barrier_protocol_20261011.json').read_text())
    frozen = {r['task'] for r in protocol['rows'] if r['split'] == 'training'}
    assert {task for task, _ in PLANNED} <= frozen
    state = dict(pid=os.getpid(), phase='waiting_for_original_base_stage_validation' if PREFIX_STAGE else 'waiting_for_original_base_cache_hit', started_at=utc(),
                 model_calls=0, task_selection='Frozen two additional training groups; no actor outcomes examined',
                 maximum_parallel_native_preparations=3, children=[])
    labels = list(INITIAL)
    def save():
        state['at'] = utc()
        OUTPUT.write_text(json.dumps(state, indent=2) + '\n')
    save()
    next_task = 0
    cache_hit = False
    while True:
        progress = ROOT / 'artifacts' / ('tmax_env_probe_task_000001_e67d5628_' + INITIAL[0] + '_20261011/native_build_progress.json')
        try:
            meta = json.loads(progress.read_text()) if progress.exists() else {}
            verified = meta.get('native_original_prefix_stage', {}).get('validated') is True if PREFIX_STAGE else meta.get('original_base_cache_hit') is True
            cache_hit = cache_hit or verified
        except (OSError, json.JSONDecodeError):
            pass
        first = rows(INITIAL[0])
        if first and first[0].get('cleanup_complete') and not cache_hit:
            state.update(phase='stopped_original_native_cache_not_verified', first_task_error=first[0].get('error'))
            save()
            return
        active = sum(not r.get('cleanup_complete', False) for label in labels for r in rows(label))
        active += sum(not rows(child['label']) for child in state['children'])
        state['active_native_preparations'] = active
        state['original_base_cache_hit_verified'] = cache_hit and not PREFIX_STAGE
        state['original_native_prefix_stage_validated'] = cache_hit and PREFIX_STAGE
        state['prefix_proof_mechanism'] = 'Exact original stage Config/rootfs/foreign-fixture native validation' if PREFIX_STAGE else 'Original Dockerfile actual legacy build cache hit'
        if next_task < len(PLANNED) and cache_hit and active < 3:
            task, label = PLANNED[next_task]
            command = ['/cpfs01/pnx/miniconda3/envs/tb2.1/bin/python', '-m', 'scripts.probe_tmax_training_environment',
                       '--task', task, '--run-label', label,
                       '--task-root', str(ROOT / 'data/tmax_executable_cohort16_tasks_20261011'),
                       '--native-cache-directory', str(ROOT / 'artifacts/tmax_native_training_image_cache_training5_20261011'),
                       '--native-build-cache-record', str(PREFIX), '--retry-original-public-base',
                       '--public-setup-wheel-manifest', str(WHEELS)]
            if PREFIX_STAGE:
                command.append('--native-original-prefix-stage')
            environment = os.environ.copy()
            for key in ['http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'all_proxy', 'ALL_PROXY']:
                environment.pop(key, None)
            environment['PYTHONPATH'] = str(ROOT) + ':/cpfs01/pnx/terminal-bench-2-1'
            environment['LITELLM_LOCAL_MODEL_COST_MAP'] = 'True'
            log = ROOT / 'logs' / ('tmax_training_environment_probe_' + label + '_20261011.log')
            # Record an irreversible queue claim before launching; a crash
            # never causes an implicit replay of a non-idempotent public post.
            child = dict(task=task, label=label, phase='claimed_once', command=command,
                         preparation_manifest=str(ROOT / 'artifacts' / ('tmax_training_environment_probe_' + label + '_20261011.json')),
                         log=str(log), claimed_at=utc())
            state['children'].append(child)
            state['phase'] = 'running_fixed_native_preparations'
            save()
            with log.open('a') as handle:
                process = subprocess.Popen(command, cwd=ROOT, env=environment,
                                           stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)
            child.update(pid=process.pid, phase='launched', launched_at=utc())
            labels.append(label)
            next_task += 1
            save()
            time.sleep(5)
            continue
        if next_task == len(PLANNED) and all(rows(label) and all(r.get('cleanup_complete') for r in rows(label)) for label in labels):
            state.update(phase='finished', ended_at=utc(),
                         final_tasks=[dict(task=r['name'], passed=r.get('passed'), cleanup_complete=r.get('cleanup_complete'))
                                      for label in labels for r in rows(label)])
            save()
            return
        save()
        time.sleep(30)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--use-original-prefix-stage', action='store_true')
    args = parser.parse_args()
    if args.use_original_prefix_stage:
        PREFIX_STAGE = True
        OUTPUT = ROOT / 'artifacts/tmax_training5_remaining_native_prefix_stage_queue_20261011.json'
        INITIAL = ['training5_common_prefix_stage_retry', 'training5_slim_native']
    main()
