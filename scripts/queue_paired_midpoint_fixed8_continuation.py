"""Owned original-order remaining7 queue, independent prior admissions, once only."""
import json,os,subprocess,time
from datetime import datetime,timezone
from pathlib import Path
from scripts.shared_endpoint_actor_reservations import acquire,adopt,release,snapshot,process_live
ROOT=Path('/cpfs01/pnx/power_agent')
PROTOCOL=ROOT/'artifacts/paired_training_cohort8_midpoint_piM_L8192_fixed8_continuation_protocol_20261012.json'
PRELAUNCH=ROOT/'artifacts/paired_midpoint_fixed8_continuation_prelaunch_round26_20261012.json'
OUTPUT=ROOT/'artifacts/paired_midpoint_fixed8_continuation_queue_round26_20261012.json'
def stamp():return datetime.now(timezone.utc).isoformat()
def persist(data):data['updated_at']=stamp();OUTPUT.write_text(json.dumps(data,indent=2)+'\n')
def readiness(r):
    cache_path=Path(r['native_cache_record']);cache=json.loads(cache_path.read_text());canary=json.loads(Path(r['own_initial_fork_canary']).read_text())
    if not all(cache.get(k)is True for k in ('native_task_canary_passed','fixtures_present','task_environment_ready'))or cache.get('phase')!='ready'or cache.get('declared_public_python_dependencies_complete')is False:raise RuntimeError('Own-task cache is not strictly native-ready')
    archive=Path(cache['archive'])
    if not archive.exists()or archive.stat().st_size!=cache['archive_bytes']:raise RuntimeError('Own exact original archive unavailable')
    if not all(canary.get(k)is True for k in ('passed','cleanup_complete','native_import_validated'))or canary['task']!=r['task']or Path(canary['cache_record']).resolve()!=cache_path.resolve()or canary.get('collection_capture_batches')!=0:raise RuntimeError('Own-task native initial-fork cleanup/cache proof mismatch')
    return dict(cache=str(cache_path),canary=r['own_initial_fork_canary'],ready=True)
def main():
    if OUTPUT.exists():raise RuntimeError('Owned fixed-order queue already has a manifest; no automatic replay/reload')
    protocol=json.loads(PROTOCOL.read_text());pre=json.loads(PRELAUNCH.read_text())
    if protocol.get('actor_launch_authorized')is not True:raise RuntimeError('Continuation review has not been authorized')
    rows=[dict(r,phase='queued',pid=None,reservation=None)for r in pre['remaining_configurations']]
    data=dict(pid=os.getpid(),started_at=stamp(),phase='running',protocol=str(PROTOCOL),source_prelaunch=str(PRELAUNCH),
        models_or_strata_pooled=False,original8_order=protocol['original8_group_order'],planned_remaining_pairs=14,
        role_pair_limits=protocol['concurrent_model_pairs_per_role'],combined_shared_cap=4,no_c19_rerun=True,no_heldout=True,automatic_retry=False,rows=rows)
    persist(data);children={}
    while True:
        for r in rows:
            if r['phase']!='driver_live' or process_live(r['pid']):continue
            child=children[r['pid']];code=child.poll()
            role_config=json.loads(Path(r['configuration']).read_text());directory=Path(role_config['trials_dir'])/role_config['trial_name'];collection=directory/'collection.json'
            r.update(phase='terminal',exit_code=code,ended_at=stamp(),trial=str(directory),driver_terminal=True)
            if collection.exists():
                c=json.loads(collection.read_text());r.update(collection_status=c.get('status'),midpoint_status=c.get('midpoint_status'),midpoint_missing_reason=c.get('midpoint_missing_reason'),midpoint_valid=c.get('midpoint_pair_validity',{}).get('valid'),supervised_labels=c.get('midpoint_supervised_labels'),aggregate_returned_tokens=c.get('aggregate_returned_tokens'),native_cleanup=c.get('native_trial_cleanup_log_evidence'))
            else:r['collection_status']='missing_collection_not_zero_label'
            # Drivers normally release after Trial finalization; clear only a
            # terminal owner's leftover claim, preserving its native/error log.
            if any(x['token']==r['reservation']['token']for x in snapshot()['reservations']):release(r['reservation']['token'],reason='owned_midpoint_driver_terminal_no_automatic_replay')
            persist(data)
        for role in ('Q36','Q35'):
            active=sum(r['role']==role and r['phase']=='driver_live' and process_live(r['pid'])for r in rows)
            for r in [r for r in rows if r['role']==role and r['phase']in ('queued','waiting_shared_capacity')]:
                if active>=data['role_pair_limits'][role]:break
                try:r['native_readiness']=readiness(r)
                except Exception as error:r.update(phase='terminal_native_gate_error',native_gate_error=type(error).__name__+': '+str(error),ended_at=stamp());persist(data);continue
                cfg=json.loads(Path(r['configuration']).read_text());name=cfg['trial_name'];endpoint=r['endpoint']
                claim=acquire(endpoint,2,name,'paired-midpoint-collection')
                if claim is None:r['phase']='waiting_shared_capacity';persist(data);break
                env=os.environ.copy()
                for key in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','all_proxy','ALL_PROXY'):env.pop(key,None)
                env['LITELLM_LOCAL_MODEL_COST_MAP']='True';env['PAIRED_'+role+'_RESERVATION_TOKEN']=claim['token']
                log=ROOT/'logs'/(name+'.log')
                try:
                    with log.open('ab',buffering=0)as stream:child=subprocess.Popen(r['argv_after_root_review'],cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
                    assigned=adopt(claim['token'],owner_pid=child.pid);children[child.pid]=child
                    r.update(phase='driver_live',pid=child.pid,reservation=assigned,log=str(log),launched_at=stamp(),six_proxy_variables_unset=True)
                    active+=1
                except Exception as error:
                    release(claim['token'],reason='owned_midpoint_spawn_failure_no_automatic_replay');r.update(phase='terminal_spawn_error',spawn_error=type(error).__name__+': '+str(error),ended_at=stamp())
                persist(data)
        if all(r['phase'].startswith('terminal')for r in rows):
            data.update(phase='all_remaining14_terminal',ended_at=stamp());persist(data);return
        persist(data);time.sleep(180)
if __name__=='__main__':main()
