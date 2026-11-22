"""Fixed remaining-five training-group schedule with conservative actor capacity.

Only lifecycle completion frees slots: no ordering/retry based on actor labels.
Zero-model prep VMs are separate from actual model-actor upper bounds.
"""
import argparse
import asyncio
import json
import os
import time
from pathlib import Path
from scripts.paired_external_collection_support import ROOT, INITIAL_HEAD_PROTOCOL
from scripts.queue_paired_initial_external_pilot import PYTHON, utc

OUTPUT = ROOT / 'artifacts/paired_initial_external_remaining_training_queue_20261011.json'
CACHE = ROOT / 'artifacts/tmax_native_training_image_cache_training5_20261011'
PREPARATIONS = {
    'task_000001_e67d5628': 'tmax_training_environment_probe_training5_common_base_first_20261011.json',
    'task_000002_81d660f3': 'tmax_training_environment_probe_training5_slim_native_20261011.json',
    'task_000002_8be5378a': 'tmax_training_environment_probe_training5_audio_8be_20261011.json',
    'task_000003_2a1af405': 'tmax_training_environment_probe_training5_audio_2a1_20261011.json',
    'task_000003_b73a4413': 'tmax_training_environment_probe_training5_slim_native_20261011.json',
}
EXISTING = [ROOT / f'artifacts/paired_initial_external_{tag}_pilot_queue_20261011.json' for tag in ('f8', 'c19')]


def terminal(phase):
    return phase == 'completed_bounded_pilots' or phase.startswith('terminal_')


async def main(resume=False, e67d_stage_repair=False, native_first_model_admission=False):
    if OUTPUT.exists() and not resume: raise RuntimeError('Remaining-five owner exists; do not duplicate queued pairs')
    protocol = json.loads(INITIAL_HEAD_PROTOCOL.read_text())
    rows = [r for r in protocol['rows'] if r['task'] in PREPARATIONS]
    if len(rows) != 5 or any(r['split'] != 'training' or r['fit_allowed'] is not True for r in rows):
        raise RuntimeError('Fixed original five training groups changed')
    records = []
    for i, row in enumerate(rows):
        task = row['task']; tag = task.rsplit('_', 1)[-1]
        endpoint = 'http://109.22.128.' + ('153' if i % 2 == 0 else '157') + ':18600/v1'
        args = [PYTHON, '-m', 'scripts.run_paired_initial_external_group_queue', '--task', task, '--tag', tag,
                '--cache', str(CACHE), '--preparation', str(ROOT / 'artifacts' / PREPARATIONS[task]), '--q36-api-base', endpoint]
        records.append(dict(task=task, public_instruction_group=row['public_instruction_group'], tag=tag,
                            phase='queued_capacity_then_exact_ready', q36_endpoint=endpoint, q35_endpoint='http://109.22.128.161:18600/v1',
                            argv=args, manifest=str(ROOT / f'artifacts/paired_initial_external_{tag}_pilot_queue_20261011.json'),
                            log=str(ROOT / f'artifacts/paired_initial_external_{tag}_group_queue_20261011.log')))
    manifest = dict(pid=os.getpid(), started_at=utc(), phase='running_fixed_training_group_queue', protocol=str(INITIAL_HEAD_PROTOCOL),
                    original_training_groups=8, original_heldout_groups=8, planned_pairs_per_model_training=8,
                    planned_pairs_per_model_heldout=8, heldout_actors_started_by_this_queue=0,
                    groups=records, group_order='Original protocol row order, never changed using reward or mixed-label status',
                    capacity_scope='At most two active group owners including existing f8/c19; each group owns at most two Q35 model continuations on161. Prepared VMs/canaries are zero-model.',
                    maximum_active_q35_model_continuations=4, maximum_active_model_continuations_per_group=4,
                    original_145_152_extra_research_slots=0, automatic_retries=0, scorer_fitted=False)
    if resume:
        manifest=json.loads(OUTPUT.read_text()); records=manifest['groups']
        previous_pid=manifest['pid']
        if Path(f'/proc/{previous_pid}').exists(): raise RuntimeError('Previous scheduler still live: do not create two owners')
        manifest.setdefault('scheduler_owner_history',[]).append(dict(pid=previous_pid, adopted_at=utc(), active_group_children=[r.get('pid') for r in records if r['phase']=='running_group_owner']))
        manifest.update(pid=os.getpid(), resumed_at=utc(), phase='running_fixed_training_group_queue')
    if e67d_stage_repair:
        if not resume: raise RuntimeError('Distinct setup repair is only an explicit resume of the existing planned group')
        record=next(r for r in records if r['task']=='task_000001_e67d5628')
        old_group=json.loads(Path(record['manifest']).read_text())
        if old_group['phase']!='terminal_preparation_failed' or any(p['phase']!='not_started' for p in old_group['pilots']):
            raise RuntimeError('Stage repair requires actual zero-actor preparation failure, never an actor retry')
        record.setdefault('preparation_owner_history',[]).append({k:v for k,v in record.items() if k!='preparation_owner_history'})
        tag='e67d5628-stage-ready'
        record.update(tag=tag, phase='queued_capacity_then_exact_ready',
            manifest=str(ROOT/f'artifacts/paired_initial_external_{tag}_pilot_queue_20261011.json'),
            log=str(ROOT/f'artifacts/paired_initial_external_{tag}_group_queue_20261011.log'),
            setup_repair_scope='Root explicitly authorized distinct Docker common-prefix-stage preparation repair. Previous zero-actor setup failure and cost preserved; still only one planned actual model pair per prior.')
        record['argv']=[PYTHON,'-m','scripts.run_paired_initial_external_group_queue','--task',record['task'],'--tag',tag,'--cache',str(CACHE),
            '--preparation',str(ROOT/'artifacts/tmax_training_environment_probe_training5_common_prefix_stage_retry_20261011.json'),'--q36-api-base',record['q36_endpoint']]
        for key in ('pid','return_code','finished_at','started_at','result_readback','group_phase'): record.pop(key,None)
    if native_first_model_admission:
        manifest.update(native_first_model_admission=True,maximum_concurrent_native_setup_owners=2,
            capacity_scope='At most two native setup/canary owners; passed-canary model drivers acquire independently under the central cap4 registry. Model-waiting/completed pilots do not block future native setup.')
        for record in records:
            if record['phase']=='queued_capacity_then_exact_ready' and '--native-first-model-admission'not in record['argv']:
                record['argv'].append('--native-first-model-admission')
    def save(): OUTPUT.write_text(json.dumps(manifest, indent=2)+'\n')
    save(); print('REMAINING_TRAINING_QUEUE_START', os.getpid(), str(OUTPUT), flush=True)
    processes = {}; logs = {}; started = time.monotonic()
    try:
        while True:
            active_existing = []
            for path in EXISTING:
                if path.exists():
                    d = json.loads(path.read_text())
                    if not terminal(d['phase']): active_existing.append(dict(task=d['task'], phase=d['phase']))
            active_owned = 0
            for record in records:
                process = processes.get(record['task'])
                if process is None:
                    if record['phase']!='running_group_owner': continue
                    path=Path(record['manifest']); child=json.loads(path.read_text()) if path.exists() else None
                    if child and terminal(child['phase']):
                        record.update(phase='completed_group_owner', group_phase=child['phase'], finished_at=utc(),
                            adopted_live_child=True, result_readback=[p.get('result_readback') for p in child['pilots']])
                    elif Path(f'/proc/{record["pid"]}').exists():
                        active_owned+=int(not manifest.get('native_first_model_admission') or not child or child['phase']!='running_two_independent_model_training_pilots');record.update(adopted_live_child=True,group_phase=child['phase'] if child else 'owner_starting')
                    else:record.update(phase='terminal_group_owner_error',error='Adopted child exited without terminal owner manifest; no retry')
                    continue
                if process.returncode is None:
                    path = Path(record['manifest'])
                    child=json.loads(path.read_text())if path.exists()else None
                    active_owned += int(not manifest.get('native_first_model_admission')or not child or child['phase']!='running_two_independent_model_training_pilots')
                    if child: record['group_phase'] = child['phase']
                elif record['phase'] == 'running_group_owner':
                    record.update(phase='completed_group_owner' if process.returncode == 0 else 'terminal_group_owner_error', return_code=process.returncode, finished_at=utc())
                    path = Path(record['manifest'])
                    if path.exists():
                        d = json.loads(path.read_text()); record.update(group_phase=d['phase'], result_readback=[p.get('result_readback') for p in d['pilots']])
                    logs.pop(record['task']).close()
            pending = [r for r in records if r['phase'] == 'queued_capacity_then_exact_ready']
            capacity = 2 - len(active_existing) - active_owned
            for record in pending[:max(0, capacity)]:
                if Path(record['manifest']).exists(): raise RuntimeError('Planned group already has a different owner')
                log = Path(record['log']).open('w'); logs[record['task']] = log
                process = await asyncio.create_subprocess_exec(*record['argv'], cwd=str(ROOT), stdout=log, stderr=asyncio.subprocess.STDOUT,
                                                               env=dict(os.environ, LITELLM_LOCAL_MODEL_COST_MAP='True'))
                processes[record['task']] = process
                record.update(phase='running_group_owner', pid=process.pid, started_at=utc())
            manifest.update(active_existing_groups=active_existing, last_capacity_observation_at=utc()); save()
            if all(r['phase'] in ('completed_group_owner', 'terminal_group_owner_error') for r in records): break
            if time.monotonic() - started > 21600:
                manifest.update(phase='terminal_capacity_or_prepare_wait_timeout', finished_at=utc()); save(); return
            await asyncio.sleep(180)
        manifest.update(phase='completed_fixed_remaining_training_groups', finished_at=utc()); save()
        print('REMAINING_TRAINING_QUEUE_END', str(OUTPUT), flush=True)
    finally:
        # Never cancel live child owners/actors merely because the observation
        # scheduler exits or a tool call ends. Their manifests retain ownership.
        for log in logs.values(): log.close()


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume',action='store_true');parser.add_argument('--e67d-stage-repair',action='store_true')
    parser.add_argument('--native-first-model-admission',action='store_true')
    args=parser.parse_args();asyncio.run(main(args.resume,args.e67d_stage_repair,args.native_first_model_admission))
