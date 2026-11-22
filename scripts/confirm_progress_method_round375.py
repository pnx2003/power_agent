"""Run a fixed feedback method, component removals, and predeclared replications."""
import argparse
from dataclasses import asdict
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT=Path('/cpfs01/pnx/power_agent')
sys.path.insert(0,str(ROOT))
from scripts import run_research_supplement_round326 as helper
from scripts.explore_clawarena_phases_round367 import freeze_source,bootstrap,live
from power_agent.progress_sampling_round355 import RECIPES

R=ROOT/'artifacts/progress_confirmation_round375_20261025'
TB=ROOT/'artifacts/progress_exploration_round355_20261025'
CLAW=ROOT/'artifacts/clawarena_phase_exploration_round367_20261025'
OLD=helper.D
PYTHON=helper.PYTHON
ENDPOINTS=[f'http://109.22.128.{n}:18600' for n in (167,160,170,139,147,161,149,168)]+['http://127.0.0.1:18610']
PRIMARY='typed_adaptive_stall'
ABLATIONS=['typed_no_loop','ablate_error_types','ablate_adaptive_strength','ablate_precision_action']
CONTROLS=['fixed_explore','fixed_t080_p050']
SEEDS=[222,333,444]


def read(path,default=None):
    return json.loads(path.read_text()) if path.exists() else default


def write(path,value):helper.write(path,value)


def environment():
    env=dict(os.environ,TOKENIZERS_PARALLELISM='false',RAYON_NUM_THREADS='1',OMP_NUM_THREADS='1',
             MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
    for key in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','all_proxy','ALL_PROXY'):env.pop(key,None)
    return env


def spawn(command,log,env=None):
    log.parent.mkdir(parents=True,exist_ok=True)
    with log.open('a') as stream:
        return subprocess.Popen(list(map(str,command)),cwd=ROOT,env=env or environment(),
            stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)


def tb_job(policy,seed,stage='ablation'):
    plan=read(TB/'plan.json')
    template=next(j for j in plan['jobs'] if j['policy']==PRIMARY and j['seed']==111)
    job=json.loads(json.dumps(template))
    for key in ['pid','valid','passed','control_passed','common_n','net_passes','started_at',
                'worker_exit_code','unstarted_attempt_offsets','scope_extension_from_worker_pid']:
        job.pop(key,None)
    job.update(id=f'confirm375_{policy}_s{seed}',policy=policy,seed=seed,stage=stage,scope='full',
               tasks=plan['full_tasks'],state='queued',recipe=asdict(RECIPES[policy]),
               source_snapshot=str(R/'terminal_source'),attempt_limit=3,
               task_endpoints={t:ENDPOINTS[i%8] for i,t in enumerate(plan['full_tasks'])})
    return job


def profile(policy,seed,stage='ablation'):
    return dict(name=f'confirm375_{policy}_s{seed}',policy=policy,seed=seed,scope='full',stage=stage,
                recipe=asdict(RECIPES[policy]),source_snapshot=str(R/'gateway_source'))


def prepare():
    R.mkdir(parents=True,exist_ok=True)
    path=R/'plan.json'
    if path.exists():return read(path)
    freeze_source(R/'gateway_source')
    shutil.copytree(TB/'terminal_source_round370',R/'terminal_source',
                    ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copy2(ROOT/'power_agent/progress_sampling_round355.py',R/'terminal_source/power_agent/progress_sampling_round355.py')
    for name,source in [('skills_template.json',OLD/'skills_template.json'),('assets',OLD/'assets')]:
        (R/name).symlink_to(source)
    # Fixed names and full declared scope; no selecting a new winner per benchmark.
    tasks=[row['task'] for row in read(R/'skills_template.json')]
    jobs=[]
    for policy in [PRIMARY]+CONTROLS+ABLATIONS+['action_presence0']:
        jobs.append(dict(id=f'skills_{policy}_s111',benchmark='skillsbench',policy=policy,seed=111,
            tasks=tasks,scope='full',phase='queued',progress_profile=asdict(RECIPES[policy]),
            source_snapshot=str(R/'gateway_source'),shared_physical_slots=True))
    plan=dict(at=helper.now(),primary=PRIMARY,ablation_policies=ABLATIONS,replication_seeds=SEEDS,
        endpoints=ENDPOINTS,physical_cap_per_endpoint=8,max_parallel_skills_batches=2,vm_workers_per_batch=16,
        skills_tasks=len(tasks),skills_jobs=jobs,registered_replications=[],
        replication_gate='Seed111 full candidate beats fixed_explore AND strongest completed full static; actual intervention required. Then run all3 declared fresh seeds against both fixed_explore and the frozen strongest static, regardless of intermediate results.',
        analysis='Report all seeds, paired task/scenario differences and costs; do not stop after a favorable seed. Seed111 is exploratory.',
        fidelity='Official prompts, skills, tasks, resources, verifiers and budgets retained. Missing infrastructure outcomes stay unknown.',
        experiment='Same typed_adaptive_stall recipe across all3 benchmarks; ablations remove one component each.')
    tb=read(TB/'additional_jobs.json',dict(jobs=[]))
    tb['confirmation_managed_round375']=True
    for policy in ABLATIONS:
        job=tb_job(policy,111)
        # Existing no-loop full run is exactly this ablation; do not duplicate.
        if policy=='typed_no_loop':continue
        if not any(j['id']==job['id'] for j in tb['jobs']):tb['jobs'].append(job)
    write(TB/'additional_jobs.json',tb)
    claw=read(CLAW/'additional_profiles_round375.json',dict(profiles=[],force_full=[],seed_controls={}))
    claw['force_full']=list(set(claw['force_full'])|{PRIMARY})
    for policy in ABLATIONS:
        p=profile(policy,111)
        if not any(q['name']==p['name'] for q in claw['profiles']):claw['profiles'].append(p)
    write(CLAW/'additional_profiles_round375.json',claw)
    write(path,plan)
    return plan


def values(benchmark):
    """Only full coverage qualifies for the replication gate."""
    if benchmark=='terminalbench':
        plan=read(TB/'plan.json');n=len(plan['full_tasks']);rows=[]
        if any(j['seed']==111 and j['policy'].startswith('fixed_') and j['state'] in ('queued','running')
               for j in plan['jobs']):return []
        for job in plan['jobs']:
            if job['seed']!=111:continue
            scores=read(TB/'jobs'/job['id']/'terminal_scores.json',{}).get('scores',{})
            if len(scores)==n:rows.append(dict(policy=job['policy'],score=sum(scores.values())/n,source=job))
        base=read(Path(plan['control_source']))['scores']
        rows.append(dict(policy='fixed_explore',score=sum(base.values())/n,source=None))
        return rows
    if benchmark=='clawarena':
        report=read(CLAW/'report.json');n=len(read(CLAW/'plan.json')['all_tasks'])
        return [dict(policy=p['profile'],score=p['score']['sms'],source=p) for p in report['profiles']
                if p.get('seed',111)==111 and p['valid']==n]
    plan=read(R/'plan.json');rows=[]
    for job in plan['skills_jobs']:
        if job['seed']!=111:continue
        manifest=read(R/'jobs'/job['id']/'manifest.json',dict(rows=[]))
        valid=[r for r in manifest['rows'] if r.get('valid')]
        if len(valid)==len(job['tasks']):rows.append(dict(policy=job['policy'],score=sum(r['reward'] for r in valid)/len(valid),source=job))
    return rows


def gate(rows):
    candidate=next((r for r in rows if r['policy']==PRIMARY),None)
    controls=[r for r in rows if r['policy'].startswith('fixed_')]
    fixed=next((r for r in controls if r['policy']=='fixed_explore'),None)
    stronger=next((r for r in controls if r['policy']=='fixed_t080_p050'),None)
    if candidate is None or fixed is None or stronger is None:return None
    control=max(controls,key=lambda r:(r['score'],r['policy']))
    if candidate['score']<=max(control['score'],fixed['score']):return None
    return dict(candidate_policy=PRIMARY,control_policy=control['policy'],
                candidate_score=candidate['score'],control_score=control['score'])


def intervention(benchmark):
    if benchmark=='terminalbench':
        from scripts.explore_progress_round355 import intervention_observed
        j=next(j for j in read(TB/'plan.json')['jobs'] if j['policy']==PRIMARY and j['seed']==111)
        return intervention_observed(j)
    if benchmark=='clawarena':
        from power_agent.clawarena_validation_round374 import observed_intervention
        p=read(CLAW/'plan.json');pr=next(p for p in p['profiles'] if p['name']==PRIMARY)
        return observed_intervention(CLAW,p,pr)
    journal=R/'jobs'/f'skills_{PRIMARY}_s111'/'sampling_stages.jsonl'
    if not journal.exists():return False
    for line in journal.open():
        for stage in json.loads(line).get('stages',[]):
            if stage.get('returned_tokens',0)>0 and any(stage['parameters'].get(k,v)!=v for k,v in
                dict(temperature=1.,presence_penalty=.5).items()):return True
    return False


def register_replications(plan):
    for benchmark in ['terminalbench','clawarena','skillsbench']:
        if benchmark in plan['registered_replications']:continue
        result=gate(values(benchmark))
        if result is None or not intervention(benchmark):continue
        policies=list(dict.fromkeys([PRIMARY,'fixed_explore',result['control_policy']]))
        if benchmark=='terminalbench':
            add=read(TB/'additional_jobs.json')
            for seed in SEEDS:
                for policy in policies:
                    j=tb_job(policy,seed,'replication')
                    if not any(k['id']==j['id'] for k in add['jobs']):add['jobs'].append(j)
            write(TB/'additional_jobs.json',add)
        elif benchmark=='clawarena':
            add=read(CLAW/'additional_profiles_round375.json')
            for seed in SEEDS:
                add['seed_controls'][str(seed)]=profile('fixed_explore',seed)['name']
                for policy in policies:
                    p=profile(policy,seed,'replication')
                    if not any(q['name']==p['name'] for q in add['profiles']):add['profiles'].append(p)
            write(CLAW/'additional_profiles_round375.json',add)
        else:
            template=plan['skills_jobs'][0]
            for seed in SEEDS:
                for policy in policies:
                    job=dict(template,id=f'skills_{policy}_s{seed}',policy=policy,seed=seed,phase='queued',
                             stage='replication',progress_profile=asdict(RECIPES[policy]))
                    if not any(j['id']==job['id'] for j in plan['skills_jobs']):plan['skills_jobs'].append(job)
        plan['registered_replications'].append(benchmark)
        write(R/f'{benchmark}_replication_freeze.json',dict(at=helper.now(),seeds=SEEDS,policies=policies,**result))


def skills_worker(identifier):
    plan=read(R/'plan.json');job=next(j for j in plan['skills_jobs'] if j['id']==identifier)
    folder=R/'jobs'/identifier;folder.mkdir(parents=True,exist_ok=True)
    ordinal=next(i for i,j in enumerate(plan['skills_jobs']) if j['id']==identifier)
    helper.D=R;helper.PORT=job.get('gateway_port',plan.get('gateway_port_base',19400)+ordinal)
    write(folder/'job.json',job)
    manifest=read(folder/'manifest.json')
    if manifest is not None:
        for row in manifest['rows']:
            if not row.get('valid') and row['phase'] not in ('resource_blocked','running'):
                row.update(phase='queued',attempt_limit=max(row.get('attempt_limit',2),len(row.get('attempts',[]))+2))
        write(folder/'manifest.json',manifest)
        prior=folder/'terminal.json'
        if prior.exists():prior.rename(folder/f'terminal_before_resume_{time.time_ns()}.json')
    env=helper.environment(folder)
    env.update(environment(),RESEARCH_VM_WORKERS=str(plan['vm_workers_per_batch']),
               SKILLSBENCH_VM_PREPARATIONS='8',
               SKILLSBENCH_VM_ALLOCATION_ATTEMPTS='0',SKILLSBENCH_VM_START_INTERVAL='3',
               SKILLSBENCH_CONCURRENCY_PER_ARM='72',
               SKILLSBENCH_READINESS_FILES=','.join(str(p) for p in (R/'readiness').glob('*.json')),
               SKILLSBENCH_BACKEND_ALLOWLIST=','.join(ENDPOINTS))
    # Preserve live remote BenchFlow processes and their reasoning-history gateway
    # when changing only local intake/collection orchestration.
    class AdoptedGateway:
        def __init__(self,pid):self.pid=pid
        def poll(self):return None if live(self.pid) else 0
        def terminate(self):
            import signal
            if live(self.pid):os.kill(self.pid,signal.SIGTERM)
    gateway=None
    for path in Path('/proc').glob('[0-9]*/environ'):
        try:
            args=path.with_name('cmdline').read_bytes()
            if b'research_sampling_gateway_round326' in args and (
                    b'RESEARCH_JOB_FILE='+str(folder/'job.json').encode()+b'\0') in path.read_bytes():
                gateway=AdoptedGateway(int(path.parent.name));break
        except (FileNotFoundError,ProcessLookupError,PermissionError):pass
    if gateway is None:
        gateway=spawn([PYTHON,'-c',bootstrap(R/'gateway_source','scripts.research_sampling_gateway_round326')],folder/'gateway.log',env)
    try:
        with helper.httpx.Client(trust_env=False,timeout=3) as client:
            for _ in range(120):
                if gateway.poll() is not None:raise RuntimeError('Skills gateway exited')
                try:
                    response=client.get(f'http://127.0.0.1:{helper.PORT}/health')
                    if response.status_code==200 and response.json().get('backends'):break
                except helper.httpx.ConnectError:pass
                time.sleep(.5)
            else:raise RuntimeError('Skills gateway readiness timeout')
        if not read(folder/'preflight/result.json',{}).get('passed'):helper.preflight(folder,job)
        # Each parallel cohort owns its VMs. Old lost sessions are replaced by
        # the existing retry runner; no live VM is shared between conditions.
        previous=folder/'vm_predecessor';previous.mkdir(exist_ok=True)
        write(previous/'retry_controller_round315.json',dict(workers={}))
        result=helper.skills_job(folder,job,env,previous,{})
        write(folder/'terminal.json',dict(at=helper.now(),**result))
    except Exception as exc:
        write(folder/'terminal.json',dict(at=helper.now(),phase='infrastructure_failed',error=repr(exc)))
        raise
    finally:
        if gateway.poll() is None:gateway.terminate()


def main():
    plan=prepare()
    with (R/'director.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        proxy_children={}
        while True:
            from power_agent.experiment_priority_round376 import defer
            primary_job=next(j for j in plan['skills_jobs'] if j['policy']==PRIMARY and j['seed']==111)
            skill_rows=read(R/'jobs'/primary_job['id']/'manifest.json',dict(rows=[]))['rows']
            skills_done=sum(bool(r.get('valid')) for r in skill_rows)==len(primary_job['tasks'])
            claw_report=read(CLAW/'report.json',dict(profiles=[]))
            claw_done=any(p['profile']==PRIMARY and p['valid']==19 for p in claw_report['profiles'])
            write(R/'primary_priority_round376.json',dict(at=helper.now(),primary_pending=not(skills_done and claw_done),
                skills_done=skills_done,clawarena_done=claw_done,policy='Finish primary seed111 before starting secondary work; preserve already-executing trials.'))
            from power_agent.skills_vm_pool_round376 import offer
            for job in plan['skills_jobs']:
                folder=R/'jobs'/job['id']
                state=read(folder/'retry_controller_round315.json',dict(workers={}))
                targets=set(state.get('worker_targets',[]))
                for identifier,worker in state['workers'].items():
                    # Resume only needs a subset of the old worker identifiers.
                    # Unselected finished VMs can supply that same cohort's allocators.
                    if job['policy']==PRIMARY and not skills_done and identifier in targets:continue
                    if worker.get('phase') in ('finished','deferred_primary_priority') and worker.get('session_id'):
                        offer(worker['session_id'],folder,once=job['policy']==PRIMARY and not skills_done)
            # Coordinators may exit while their independent trials remain live.
            # Restart only the dead coordinator; workers adopt existing trials.
            for directory,script,python in [(TB,'explore_progress_round355.py','/cpfs01/pnx/miniconda3/envs/tb2.1/bin/python'),
                    (CLAW,'explore_clawarena_phases_round367.py',PYTHON)]:
                status=read(directory/'status.json',{})
                if not live(status.get('pid',0)):
                    spawn([python,ROOT/'scripts'/script],directory/'controller.log')
            health=[]
            from scripts.explore_clawarena_phases_round367 import health as probe
            for endpoint in ENDPOINTS:
                row=probe(endpoint);health.append(row)
                name='backend_readiness_local_round376.json' if '127.0.0.1' in endpoint else f'{endpoint.split("//")[1].split(":")[0]}.json'
                write(R/'readiness'/name,row)
            # Shared cached download front connects externally without the
            # user's proxy. Runtime requests are served from local archives.
            import socket
            for port,script in [(18841,'skillsbench_download_proxy_round320.py'),(18844,'skillsbench_runtime_proxy_round322.py')]:
                with socket.socket() as sock:available=sock.connect_ex(('127.0.0.1',port))==0
                if not available:proxy_children[port]=spawn([PYTHON,ROOT/'scripts'/script],R/f'proxy_{port}.log')
            for job in plan['skills_jobs']:
                if job['phase']=='running' and not live(job['pid']):
                    result=read(R/'jobs'/job['id']/'terminal.json',{})
                    job['phase']=result.get('phase','needs_attention')
                    if job['phase']!='finished' and job.get('launches',1)<8:
                        job['phase']='queued'
            register_replications(plan)
            active=sum(j['phase']=='running' for j in plan['skills_jobs'])
            for job in plan['skills_jobs']:
                if active>=plan['max_parallel_skills_batches']:break
                if job['phase']!='queued' or defer(job['policy'],job['seed']) or not any(r['phase']=='ready' for r in health):continue
                write(R/'plan.json',plan)
                child=spawn([PYTHON,Path(__file__),'--skills-worker',job['id']],R/'jobs'/job['id']/'worker.log')
                job.update(phase='running',pid=child.pid,launches=job.get('launches',0)+1);active+=1
            write(R/'plan.json',plan)
            write(R/'status.json',dict(at=helper.now(),pid=os.getpid(),ready_endpoints=[r['backend'] for r in health if r['phase']=='ready'],
                primary=PRIMARY,skills_jobs=[dict(id=j['id'],phase=j['phase'],seed=j['seed'],
                    valid=sum(bool(r.get('valid')) for r in read(R/'jobs'/j['id']/'manifest.json',dict(rows=[]))['rows']),
                    planned=len(j['tasks'])) for j in plan['skills_jobs']],
                registered_replications=plan['registered_replications']))
            time.sleep(30)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--prepare',action='store_true');parser.add_argument('--skills-worker')
    args=parser.parse_args()
    if args.prepare:print(json.dumps(prepare(),ensure_ascii=False))
    elif args.skills_worker:skills_worker(args.skills_worker)
    else:main()
