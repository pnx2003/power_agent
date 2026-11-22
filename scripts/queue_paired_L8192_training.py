"""All eight fixed training groups, separate L8192 stratum, atomic ready priority."""
import argparse,asyncio,json,os,time,uuid
from pathlib import Path
from scripts.paired_external_collection_support import ROOT,LOW_RESOURCE_INITIAL_HEAD_PROTOCOL,cache_record,resource_canary
from scripts.queue_paired_initial_external_pilot import PYTHON,utc
from scripts.shared_endpoint_actor_reservations import locked_registry,process_live
from harbor.models.task.task import Task

OUTPUT=ROOT/'artifacts/paired_L8192_training_queue_20261012.json'
COMMON='artifacts/tmax_native_training_image_cache_training5_20261011'
SETUPS={
 'c19dda5b':('artifacts/tmax_native_training_image_cache_public_base_retry_20261011','tmax_training_environment_probe_c19_original_base_retry_20261011.json','c19'),
 'f8baca82':('artifacts/tmax_native_training_image_cache_prepared_warm_20261011','tmax_training_environment_probe_f8_exact_image_warm_canary_20261011.json','f8'),
 '1a03ebc5':('artifacts/tmax_native_training_image_cache_transport_retry_20261011','tmax_training_environment_probe_native_marker_closure_retry_20261011.json','1a03'),
 'e67d5628':(COMMON,'tmax_training_environment_probe_training5_common_prefix_stage_retry_20261011.json',None),
 '81d660f3':(COMMON,'tmax_training_environment_probe_training5_slim_native_20261011.json',None),
 '8be5378a':(COMMON,'tmax_training_environment_probe_training5_audio_8be_20261011.json',None),
 '2a1af405':(COMMON,'tmax_training_environment_probe_training5_audio_2a1_20261011.json',None),
 'b73a4413':(COMMON,'tmax_training_environment_probe_training5_slim_native_20261011.json',None),
}

def atomic_priority_handoff(records):
    # Only proven pending native group controllers can yield a future claim.
    # Fresh readback found 81d already has real actors. Never transfer its
    # claims. Only the still-cache-pending e67d bundle yields to ready c19;
    # f8 uses normal acquire after the live original pair frees capacity.
    source_rows=[('e67d5628-stage-ready','q36',records[0],'q36'),
                 ('e67d5628-stage-ready','q35',records[0],'q35')]
    checked=[]
    for tag,oldrole,target,newrole in source_rows:
        path=ROOT/f'artifacts/paired_initial_external_{tag}_pilot_queue_20261011.json';group=json.loads(path.read_text())
        if group['phase']!='waiting_exact_usable_cache' or any(p['phase']!='not_started' for p in group['pilots']):
            raise RuntimeError('Native-ready handoff cannot replace an active model actor or completed sample')
        parent=json.loads((ROOT/'artifacts/paired_initial_external_remaining_training_queue_20261011.json').read_text())
        linked=next((r for r in parent['groups'] if r['tag']==tag and r.get('pid')==group['pid']),None)
        if not linked or not process_live(group['pid']) or not process_live(parent['pid']):raise RuntimeError('Pending child/parent ownership is not live')
        checked.append((tag,oldrole,target,newrole,{group['pid'],parent['pid']},str(path)))
    history=[]
    with locked_registry() as data:
        changes=[]
        for tag,oldrole,target,newrole,pids,path in checked:
            current=json.loads(Path(path).read_text())
            if current['phase']!='waiting_exact_usable_cache' or any(p['phase']!='not_started' for p in current['pilots']):raise RuntimeError('Original group progressed; pending-only priority handoff cancelled')
            oldjob=f'tmax-{tag}-initial-head-{oldrole}-training-pilot-20261011'
            item=next((r for r in data['reservations'] if r['job']==oldjob and r['kind']=='paired-guide-collection'),None)
            if not item or item['owner_pid'] not in pids or item['slots']!=2:raise RuntimeError('Pending owner/token changed; no unsafe priority handoff')
            expected=target['q36_endpoint'] if newrole=='q36' else 'http://109.22.128.161:18600/v1'
            if item['api_base']!=expected:raise RuntimeError('Priority handoff would change endpoint capacity')
            new=dict(token=uuid.uuid4().hex,endpoint=item['endpoint'],api_base=expected,slots=2,
                job=f'tmax-{target["tag"]}-initial-head-{newrole}-training-pilot-20261011',kind='paired-guide-collection',
                owner_pid=os.getpid(),acquired_at=utc(),native_ready_priority=True,predecessor_token=item['token'])
            changes.append((item,new,path))
        for item,new,path in changes:
            data['reservations'].remove(item)
            old=dict(item,released_at=utc(),reason='explicit_native_not_ready_priority_yield_to_L8192_stratum',pending_group_manifest=path)
            data['released'].append(old);data['reservations'].append(new);history.append(dict(yielded=old,reassigned=new))
    return history

async def main(resume=False,native_first_model_admission=False):
    if OUTPUT.exists()and not resume:raise RuntimeError('Fixed low-resource cohort owner already exists; no duplicate actor pair')
    if resume and not OUTPUT.exists():raise RuntimeError('Cannot adopt absent fixed cohort')
    offline=json.loads((ROOT/'artifacts/paired_L8192_offline_probe_20261012.json').read_text())
    if not offline['passed'] or offline['H']!=4096:raise RuntimeError('Offline low-resource contract has not passed')
    protocol=json.loads(LOW_RESOURCE_INITIAL_HEAD_PROTOCOL.read_text());rows=protocol['rows']
    if len(rows)!=8 or any(r['split']!='training' for r in rows):raise RuntimeError('Original eight training groups only')
    records=[]
    for i,row in enumerate(rows):
        key=row['task'].rsplit('_',1)[-1];cache,preparation,canary_tag=SETUPS[key];tag='L8192-'+key
        endpoint='http://109.22.128.'+('153' if i%2==0 else '157')+':18600/v1'
        argv=[PYTHON,'-m','scripts.run_paired_initial_external_group_queue','--task',row['task'],'--tag',tag,'--cache',str(ROOT/cache),
            '--preparation',str(ROOT/'artifacts'/preparation),'--q36-api-base',endpoint,'--protocol',str(LOW_RESOURCE_INITIAL_HEAD_PROTOCOL)]
        if canary_tag:
            report=ROOT/f'artifacts/paired-external-native-initial-fork-{canary_tag}-20261011/report.json'
            cache_path,_=cache_record(Task(row['task_path']),ROOT/cache);resource_canary(Task(row['task_path']),cache_path,report,0)
            argv.extend(['--reuse-native-canary',str(report)])
        records.append(dict(task=row['task'],group=row['public_instruction_group'],tag=tag,phase='queued',q36_endpoint=endpoint,
            argv=argv,manifest=str(ROOT/f'artifacts/paired_initial_external_{tag}_pilot_queue_20261011.json'),
            log=str(ROOT/f'artifacts/paired_initial_external_{tag}_group_queue_20261012.log')))
    manifest=dict(pid=os.getpid(),started_at=utc(),phase='running_fixed_L8192_training_stratum',protocol=str(LOW_RESOURCE_INITIAL_HEAD_PROTOCOL),
        planned_groups=8,planned_pairs_per_model=8,heldout_actor_calls=0,scorer_fitted=False,original_actor_retries=0,groups=records,
        maximum_L8192_concurrent_group_owners=2,shared_capacity_per_model_endpoint=4,
        reserved_capacity_is_not_actual_model_calls=True,original_L131072_protocol_modified=False,
        resource_claim='Recorded Q(b,deadline,controllers,pi_H4096) only; no L131072 gain certificate')
    if resume:
        manifest=json.loads(OUTPUT.read_text());previous=manifest['pid']
        if process_live(previous):raise RuntimeError('Previous low scheduler must hand off before resume')
        if manifest['protocol']!=str(LOW_RESOURCE_INITIAL_HEAD_PROTOCOL) or [r['task']for r in manifest['groups']]!=[r['task']for r in rows]:raise RuntimeError('Resume would change fixed task/protocol ordering')
        records=manifest['groups'];manifest.setdefault('scheduler_owner_history',[]).append(dict(pid=previous,adopted_at=utc(),active_group_children=[r.get('pid')for r in records if r['phase']=='running']))
        manifest.update(pid=os.getpid(),phase='running_fixed_L8192_training_stratum',resumed_at=utc())
    if native_first_model_admission:
        manifest.update(native_first_model_admission=True,maximum_concurrent_native_setup_owners=2,
            capacity_scope='At most two native setup/canary owners; passed-canary model drivers independently acquire under central cap4. Model waiters do not occupy native setup admission.')
        for record in records:
            if record['phase']=='queued' and '--native-first-model-admission'not in record['argv']:
                record['argv'].append('--native-first-model-admission')
    def save():
        tmp=OUTPUT.with_suffix('.tmp');tmp.write_text(json.dumps(manifest,indent=2)+'\n');tmp.replace(OUTPUT)
    if not resume:
        save();manifest['native_ready_priority_handoff']=atomic_priority_handoff(records)
    save()
    print('L8192_QUEUE_START',os.getpid(),str(OUTPUT),flush=True)
    processes={};logs={};started=time.monotonic()
    try:
        while True:
            active=0
            for record in records:
                proc=processes.get(record['task'])
                if proc is None:
                    if record['phase']!='running':continue
                    path=Path(record['manifest']);child=json.loads(path.read_text())if path.exists()else None
                    if process_live(record.get('pid')):
                        active+=int(not manifest.get('native_first_model_admission')or not child or child['phase']!='running_two_independent_model_training_pilots');record.update(adopted_live_child=True,group_phase=child['phase']if child else 'waiting_shared_pair_admission')
                    else:
                        terminal=child and child['phase']in ['completed_bounded_pilots','terminal_preparation_failed','terminal_wait_timeout','terminal_native_canary_failed']
                        record.update(phase='completed'if terminal else'terminal_owner_error',finished_at=utc(),completion_observation='Adopted owner not live; terminal child manifest observed'if terminal else'Adopted owner not live without terminal child evidence')
                        if child:record.update(group_phase=child['phase'],result_readback=[p.get('result_readback')for p in child['pilots']])
                    continue
                if proc.returncode is None:
                    path=Path(record['manifest']);child=json.loads(path.read_text())if path.exists()else None
                    active+=int(not manifest.get('native_first_model_admission')or not child or child['phase']!='running_two_independent_model_training_pilots')
                    if child:record['group_phase']=child['phase']
                elif record['phase']=='running':
                    record.update(phase='completed' if proc.returncode==0 else 'terminal_owner_error',return_code=proc.returncode,finished_at=utc())
                    path=Path(record['manifest'])
                    if path.exists():
                        d=json.loads(path.read_text());record.update(group_phase=d['phase'],result_readback=[p.get('result_readback')for p in d['pilots']])
                    logs.pop(record['task']).close()
            for record in [r for r in records if r['phase']=='queued'][:max(0,2-active)]:
                if Path(record['manifest']).exists():raise RuntimeError('Low-resource group already owned')
                log=Path(record['log']).open('w');logs[record['task']]=log
                proc=await asyncio.create_subprocess_exec(*record['argv'],cwd=str(ROOT),stdout=log,stderr=asyncio.subprocess.STDOUT,
                    env=dict(os.environ,LITELLM_LOCAL_MODEL_COST_MAP='True'))
                processes[record['task']]=proc;record.update(phase='running',pid=proc.pid,started_at=utc())
            manifest.update(last_lifecycle_observation_at=utc());save()
            if all(r['phase']in('completed','terminal_owner_error')for r in records):break
            if time.monotonic()-started>21600:
                manifest.update(phase='terminal_wait_timeout',finished_at=utc());save();return
            await asyncio.sleep(180)
        manifest.update(phase='completed_fixed_L8192_training_stratum',finished_at=utc());save()
    finally:
        for log in logs.values():log.close()
        # Live children retain their own registry claims, model histories and
        # native cleanup; do not cancel actors on scheduler observation exit.

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--resume',action='store_true');parser.add_argument('--native-first-model-admission',action='store_true');args=parser.parse_args()
    asyncio.run(main(args.resume,args.native_first_model_admission))
