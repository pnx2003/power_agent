"""One owned readiness queue: native initial fork canary, then Q36/Q35 pilots.

No automatic actor retries. Each model owns at most its primary and one suffix
continuation. Initial public checkpoint is fixed before any external label.
"""
import asyncio,json,os,sys,time,urllib.request
from datetime import datetime,timezone
from pathlib import Path
sys.path.insert(0,'/cpfs01/pnx/power_agent')
os.environ['LITELLM_LOCAL_MODEL_COST_MAP']='True'
from scripts.paired_external_collection_support import ROOT,INITIAL_HEAD_PROTOCOL,cache_record,resource_canary
from harbor.models.task.task import Task
from scripts.shared_endpoint_actor_reservations import process_live

PYTHON='/cpfs01/pnx/miniconda3/envs/tb2.1/bin/python'
TASK='task_000001_1a03ebc5'
TASK_ROOT=ROOT/'data/tmax_executable_cohort16_tasks_20261011'
CACHE=ROOT/'artifacts/tmax_native_training_image_cache_transport_retry_20261011'
GUIDE=ROOT/'data/tmax_cohort16_guide_compile_20261011/compiled_experiences.json'
PREPARATION=ROOT/'artifacts/tmax_training_environment_probe_native_marker_closure_retry_20261011.json'
OUTPUT=ROOT/'artifacts/paired_initial_external_pilot_queue_20261011.json'
CANARY_NAME='paired-external-native-initial-fork-1a03-20261011'
CANARY_REPORT=ROOT/'artifacts'/CANARY_NAME/'report.json'
CANARY_LOG=ROOT/'artifacts/paired_initial_external_native_canary_1a03_20261011.log'
PAIR_TRIALS_DIR=ROOT/'artifacts/paired_external_collection_20261011'
REUSE_PASSED_CANARY_REPORT=None
MODELS=[dict(label='q36',model='openai/Qwen/Qwen3.6-35B-A3B',api_base='http://109.22.128.148:18600/v1',tokenizer='/cpfs01/pnx/models/Qwen/Qwen3.6-35B-A3B'),
        dict(label='q35',model='openai/Qwen/Qwen3.5-35B-A3B',api_base='http://109.22.128.161:18600/v1',tokenizer='/cpfs01/models/Qwen/Qwen3.5-35B-A3B')]

def utc():return datetime.now(timezone.utc).isoformat()
def commands():
    canary=[PYTHON,'-m','scripts.probe_paired_external_native_fork','--task-root',str(TASK_ROOT),'--task',TASK,
        '--native-image-cache',str(CACHE),'--name',CANARY_NAME,'--capture-batches','0']
    pilots=[]
    for model in MODELS:
        name='tmax-1a03-initial-head-'+model['label']+'-training-pilot-20261011'
        args=[PYTHON,'-m','scripts.run_paired_external_guide_collection','--task-root',str(TASK_ROOT),'--task',TASK,
            '--native-image-cache',str(CACHE),'--compiled-guide',str(GUIDE),'--resource-canary',str(CANARY_REPORT),
            '--protocol',str(INITIAL_HEAD_PROTOCOL),'--split','training','--fit-allowed','--head-barrier',
            '--capture-batches','0','--name',name,'--model',model['model'],'--api-base',model['api_base'],
            '--tokenizer',model['tokenizer'],'--seed','2026101991']
        pilots.append(dict(**model,name=name,argv=args,phase='not_started',
            log=str(ROOT/'artifacts'/('paired_initial_external_'+model['label']+'_pilot_20261011.log')),
            trial_dir=str(ROOT/'artifacts/paired_external_collection_20261011'/name)))
    return canary,pilots

def endpoint_ready(model):
    direct=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with direct.open(model['api_base']+'/models',timeout=5) as response:data=json.load(response)
        ids=[row['id'] for row in data['data']]
        return dict(ready=model['model'].removeprefix('openai/') in ids,served_models=ids)
    except Exception as error:return dict(ready=False,error=f'{type(error).__name__}: {error}')

async def resume_existing_pilots():
    """Adopt completed/live pilots; launch only an explicitly handed-off waiter."""
    manifest=json.loads(OUTPUT.read_text())
    if process_live(manifest['pid']):raise RuntimeError('Existing group owner is still live')
    if manifest['task']!=TASK or manifest['protocol']!=str(INITIAL_HEAD_PROTOCOL):raise RuntimeError('Resume changes fixed task/protocol')
    native=resource_canary(Task(TASK_ROOT/TASK),cache_record(Task(TASK_ROOT/TASK),CACHE)[0],CANARY_REPORT,0)
    _,expected=commands()
    for old,new in zip(manifest['pilots'],expected):
        if old['argv']!=new['argv']:raise RuntimeError('Persisted pilot arguments differ from the approved scheduling handoff')
    previous=manifest['pid'];manifest.setdefault('controller_owner_history',[]).append(dict(pid=previous,adopted_at=utc()))
    manifest.update(pid=os.getpid(),resumed_at=utc(),phase='running_two_independent_model_training_pilots')
    def save():
        tmp=OUTPUT.with_suffix('.tmp');tmp.write_text(json.dumps(manifest,indent=2)+'\n');tmp.replace(OUTPUT)
    save();processes={};logs={}
    try:
        for pilot in manifest['pilots']:
            if pilot['phase']!='pending_scheduler_handoff':continue
            if process_live(pilot.get('pid')) or (Path(pilot['trial_dir'])/'collection-config.json').exists():
                raise RuntimeError('A scheduling-only handoff cannot restart an active or initialized trial')
            pilot.setdefault('driver_owner_history',[]).append(dict(pid=pilot.get('pid'),adopted_at=utc(),scope='Unstarted capacity waiter only'))
            log=Path(pilot['log']).open('a');logs[pilot['name']]=log
            process=await asyncio.create_subprocess_exec(*pilot['argv'],cwd=str(ROOT),stdout=log,stderr=asyncio.subprocess.STDOUT,
                env=dict(os.environ,LITELLM_LOCAL_MODEL_COST_MAP='True'))
            processes[pilot['name']]=process
            pilot.update(pid=process.pid,phase='running',scheduler_resumed_at=utc());save()
        while True:
            active=False
            for pilot in manifest['pilots']:
                if pilot['phase'] in ('completed','terminal_error'):continue
                process=processes.get(pilot['name'])
                if (process is not None and process.returncode is None) or (process is None and process_live(pilot.get('pid'))):
                    active=True;continue
                collection=Path(pilot['trial_dir'])/'collection.json'
                result=json.loads(collection.read_text())if collection.exists()else None
                successful=process.returncode==0 if process is not None else bool(result and str(result.get('status','')).startswith('completed'))
                pilot.update(phase='completed'if successful else'terminal_error',finished_at=utc())
                if process is not None:pilot['return_code']=process.returncode
                if result:pilot['result_readback']={k:result.get(k)for k in ('status','fit_allowed','head_barrier_status','head_pair_validity','primary_verifier_result','secondary_verifier_result','aggregate_returned_tokens')}
                save()
            if not active:break
            await asyncio.sleep(180)
        for pilot in manifest['pilots']:
            collection=Path(pilot['trial_dir'])/'collection.json'
            if collection.exists():
                result=json.loads(collection.read_text());pilot['result_readback']={k:result.get(k)for k in ('status','fit_allowed','head_barrier_status','head_pair_validity','primary_verifier_result','secondary_verifier_result','aggregate_returned_tokens')}
        manifest.update(phase='completed_bounded_pilots',finished_at=utc());save()
    finally:
        for log in logs.values():log.close()
        # A controller exit never cancels its live model drivers.

async def main():
    if OUTPUT.exists():raise RuntimeError('Owned queue manifest already exists; no duplicate queue/canary/pilots')
    canary,pilots=commands()
    manifest=dict(pid=os.getpid(),started_at=utc(),phase='waiting_exact_usable_cache',task=TASK,
        task_selection='Previously fixed source feasibility task, before any external actor or verifier label',
        protocol=str(INITIAL_HEAD_PROTOCOL),capture_batches=0,fit_group='training',
        paid_scorer_returned_tokens=0,scorer_present=False,actor_weights_changed=False,
        original_queues_changed=False,original145_152_research_capacity_used=False,
        max_actor_continuations_per_model=2,automatic_actor_retries=0,
        canary=dict(argv=canary,name=CANARY_NAME,report=str(CANARY_REPORT),phase='not_started',
            log=str(CANARY_LOG)),
        pilots=pilots,preparation_manifest=str(PREPARATION),compiled_guide=str(GUIDE),
        claim='Initial data-pipeline pilots, not method winner or heldout improvement evidence')
    def save():OUTPUT.write_text(json.dumps(manifest,indent=2)+'\n')
    save();print('OWNED_QUEUE_START',os.getpid(),str(OUTPUT),flush=True)
    started=time.monotonic()
    while True:
        condition={}
        if PREPARATION.exists():
            preparation=json.loads(PREPARATION.read_text());row=preparation['tasks'].get(TASK,{})
            condition['preparation_phase']=preparation['phase']
            condition['preparation_passed']=row.get('passed')
            condition['preparation_cleanup_complete']=row.get('cleanup_complete')
            if preparation['phase']=='finished' and row.get('passed') is not True:
                manifest.update(phase='terminal_preparation_failed',preparation_error=row.get('error'),condition=condition,finished_at=utc());save();return
        try:
            cache_path,record=cache_record(Task(TASK_ROOT/TASK),CACHE)
            condition.update(exact_cache_ready=True,cache_record=str(cache_path),cache_archive=record['archive'])
        except (FileNotFoundError,RuntimeError) as error:
            condition.update(exact_cache_ready=False,cache_wait_reason=str(error))
        if GUIDE.exists():
            record=next((r for r in json.loads(GUIDE.read_text())['records'] if r['task']==TASK),None)
            condition['compiled_guide_ready']=record is not None and record['instruction']==Task(TASK_ROOT/TASK).instruction
        else:condition['compiled_guide_ready']=False
        condition['initial_protocol_ready']=INITIAL_HEAD_PROTOCOL.exists()
        ready=condition.get('exact_cache_ready') and condition.get('preparation_passed') is True and condition.get('preparation_cleanup_complete') is True and condition['compiled_guide_ready'] and condition['initial_protocol_ready']
        manifest.update(condition=condition,last_condition_check_at=utc());save()
        if ready:
            health=await asyncio.gather(*(asyncio.to_thread(endpoint_ready,m) for m in MODELS))
            manifest['endpoint_readiness']={m['label']:h for m,h in zip(MODELS,health)};save()
            if all(h['ready'] for h in health):break
        if time.monotonic()-started>14400:
            manifest.update(phase='terminal_condition_wait_timeout',finished_at=utc());save();return
        await asyncio.sleep(180)
    async def run_process(record):
        record.update(phase='running',started_at=utc());save()
        with Path(record['log']).open('w') as log:
            process=await asyncio.create_subprocess_exec(*record['argv'],cwd=str(ROOT),stdout=log,stderr=asyncio.subprocess.STDOUT,
                env=dict(os.environ,LITELLM_LOCAL_MODEL_COST_MAP='True'))
            record['pid']=process.pid;save();record['return_code']=await process.wait()
        record.update(phase='completed' if record['return_code']==0 else 'terminal_error',finished_at=utc());save()
    manifest['phase']='running_initial_native_fork_canary';save()
    if REUSE_PASSED_CANARY_REPORT is not None:
        cache_path,_=cache_record(Task(TASK_ROOT/TASK),CACHE)
        native=resource_canary(Task(TASK_ROOT/TASK),cache_path,REUSE_PASSED_CANARY_REPORT,0)
        manifest['canary'].update(phase='reused_passed_unchanged_native_resources',return_code=0,
            source_report=str(REUSE_PASSED_CANARY_REPORT),new_model_calls=0,new_VM_calls=0,
            reuse_scope='Exact same task/cache/boundary0 and actual CPU/memory/import/shell/kernel gates. No budget policy proof from this zero-model canary.')
        save()
    else:await run_process(manifest['canary'])
    if manifest['canary']['return_code']!=0:
        manifest.update(phase='terminal_native_canary_failed',finished_at=utc());save();return
    native=json.loads(CANARY_REPORT.read_text())
    if not native.get('passed') or not native.get('cleanup_complete'):
        manifest.update(phase='terminal_native_canary_not_passed_or_not_cleaned',finished_at=utc());save();return
    manifest['phase']='running_two_independent_model_training_pilots';save()
    await asyncio.gather(*(run_process(pilot) for pilot in pilots))
    for pilot in pilots:
        collection=Path(pilot['trial_dir'])/'collection.json'
        if collection.exists():
            result=json.loads(collection.read_text());pilot['result_readback']={k:result.get(k) for k in ('status','fit_allowed','head_barrier_status','head_pair_validity','primary_verifier_result','secondary_verifier_result','aggregate_returned_tokens')}
    manifest.update(phase='completed_bounded_pilots',finished_at=utc());save()
    print('OWNED_QUEUE_END',str(OUTPUT),flush=True)

if __name__=='__main__':asyncio.run(main())
