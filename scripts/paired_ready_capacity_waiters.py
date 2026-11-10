"""Read-only, stdlib readiness evidence for future shared capacity priority.

Queued tasks and native preparation alone are not ready pair waiters. Eligibility
requires a live owner, strict exact cache/preparation cleanup and an actual passed
initial native fork canary. No reservation or actor is modified here.
"""
import json
from pathlib import Path
from scripts.shared_endpoint_actor_reservations import snapshot,process_live,canonical_endpoint

ROOT=Path(__file__).resolve().parents[1]

def read(path):
    try:return json.loads(Path(path).read_text())
    except (OSError,ValueError,TypeError):return None

def arg(argv,key):
    try:return argv[argv.index(key)+1]
    except (ValueError,IndexError):return None

def ready_waiters(registry=None):
    # Passing the already locked registry avoids recursive flock in the shared
    # admission gate. Standalone diagnostics obtain their own snapshot.
    if registry is None:registry=snapshot()
    claimed={r['job']for r in registry['reservations']};result=[]
    for filename in ['paired_initial_external_remaining_training_queue_20261011.json','paired_L8192_training_queue_20261012.json']:
        path=ROOT/'artifacts'/filename;master=read(path)
        # A scheduler-only parent handoff must not erase live native-ready
        # children from admission priority. The actual group (and any driver)
        # liveness plus strict evidence below establishes the waiter.
        if not master:continue
        for group in master['groups']:
            if group['phase'] not in ['running','running_group_owner'] or not process_live(group.get('pid')):continue
            argv=group['argv'];task=group['task'];cache_dir=arg(argv,'--cache');prep_path=arg(argv,'--preparation')
            if not cache_dir or not prep_path:continue
            cache_path=Path(cache_dir)/(task+'.json');cache=read(cache_path);prep=read(prep_path)
            prepared=(prep or{}).get('tasks',{}).get(task,{})
            if not cache or cache.get('phase')!='ready' or not all(cache.get(k)is True for k in ['native_task_canary_passed','fixtures_present','task_environment_ready']):continue
            if cache.get('declared_public_python_dependencies_complete')is False:continue
            archive=Path(cache.get('archive')or'')
            if not archive.is_file() or archive.stat().st_size!=cache.get('archive_bytes') or archive.stat().st_size<=0:continue
            if prepared.get('passed')is not True or prepared.get('cleanup_complete')is not True:continue
            group_path=Path(group['manifest']);owner=read(group_path)
            canary_path=arg(argv,'--reuse-native-canary') or (owner or{}).get('canary',{}).get('report')
            canary=read(canary_path)if canary_path else None
            if not canary or canary.get('passed')is not True or canary.get('cleanup_complete')is not True:continue
            if canary.get('collection_capture_batches')!=0 or canary.get('task')!=task or canary.get('cache_record')!=str(cache_path):continue
            if not all(canary.get(k)is True for k in ['native_import_validated','actual_cpu_memory_enforced']):continue
            if canary.get('branch_kernel_limits_match_declared_resources')!={'primary':True,'secondary':True}:continue
            if owner and owner.get('phase')=='completed_bounded_pilots':continue
            pilots=(owner or{}).get('pilots') or [dict(label=label,phase='not_started',name=f'tmax-{group["tag"]}-initial-head-{label}-training-pilot-20261011',api_base=(group.get('q36_endpoint')if label=='q36'else'http://109.22.128.161:18600/v1'))for label in ['q36','q35']]
            for pilot in pilots:
                if pilot['name']in claimed or pilot['phase']in ['completed','terminal_error']:continue
                if pilot.get('pid')and not process_live(pilot['pid']):continue
                result.append(dict(job=pilot['name'],endpoint=canonical_endpoint(pilot['api_base']),slots=2,
                    group_owner_pid=group['pid'],driver_pid=pilot.get('pid'),master_pid=master['pid'],
                    master_process_live=process_live(master['pid']),
                    master_manifest=str(path),group_manifest=str(group_path),exact_cache_record=str(cache_path),
                    preparation_manifest=prep_path,passed_initial_native_canary=str(canary_path),
                    readiness='Strict ready native cache + actual preparation cleanup + same initial fork/import/kernel canary; live unclaimed owner',
                    model_rpc_utilization_not_inferred=True))
    return result

if __name__=='__main__':print(json.dumps(ready_waiters(),indent=2))
