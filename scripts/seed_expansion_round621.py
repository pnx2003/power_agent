"""Twelve-hour matched seed expansion, independent of nominal significance."""
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import time

from scripts import prepare_fcd_refinement_round614 as prep
from scripts import run_fcd_12h_round615 as old
from scripts import skills_priority_round620 as skills
from scripts.audit_seed_triplets_round621 import D, inventory, analyze
from scripts.analyze_evidence_round593 import score_rows, paired
from scripts.queue_evidence_round593 import alive, read, write

R,P,PY=skills.R,skills.P,skills.PY
ENDPOINT='http://127.0.0.1:18624'
SEEDS=[2029,2030,2031]


def environment():
    env={k:v for k,v in os.environ.items() if k.lower() not in ['http_proxy','https_proxy','all_proxy']}
    env.update(PYTHONPATH=str(R)+':/cpfs01/pnx/terminal-bench-2-1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
        OPENBLAS_NUM_THREADS='1',AGENTBAY_LOG_LEVEL='CRITICAL',LITELLM_LOCAL_MODEL_COST_MAP='True',PYTHONUNBUFFERED='1')
    return env


def row(folder,domain,arm,stage,priority):
    spec=read(folder/'job.json')
    return dict(id=spec['id'],folder=str(folder),spec=str(folder/'job.json'),benchmark=spec['benchmark'],
        seed=spec['seed'],domain=domain,arm=arm,stage=stage,priority=priority,planned=len(spec['tasks']))


def prepare():
    if (D/'protocol.json').exists():return
    D.mkdir(exist_ok=True)
    start=time.time();cutover=read(skills.C/'window.json')['deadline_epoch']+120
    write(D/'protocol.json',dict(at=start,start_epoch=start,deadline_epoch=start+12*3600,local_cutover_epoch=cutover,
        primary_new_seeds=dict(skills=SEEDS,tb=SEEDS),additional_seeds=dict(automation=[2029],claw_window2=[2029]),
        fixed_methods='Reuse the original frozen FCD and matched Base configurations. Do not promote failed development candidates.',
        primary_analysis='Report all three newly declared seeds per benchmark, every valid zero, and paired seed/task cluster bootstrap intervals. Do not stop or select new seeds based on significance.',
        exploratory_analysis='Enumerate all complete matched three-seed combinations separately, including the number tested. Selected nominal intervals are post-selection exploratory evidence.',
        completion='Finish old full-roster TB seed2026 first. Previously paused Skills/TB runs remain paused; add fresh seeds instead.',
        priority='Skills and TB new full runs precede supplemental Automation/Claw runs. Continue previous Claw work after its original controller deadline.',
        budget='Same model weights, dtype, prompts, tools, tests, per-task limits and original scoring; change concurrency and endpoint only.',
        resources='New 109.22.128.142:18600 actor now; existing local actor after previous campaign ends. Twelve native requests per machine.',
        outcome='No guaranteed positive interval. Preserve and report all complete and incomplete runs at the fixed twelve-hour deadline.'))
    jobs=[];prep.D=D
    known=inventory()
    for seed in [2026]:
        for arm,folder in known['tb'][seed].items():
            jobs.append(row(folder,'tb',arm,'completion',0))
    sources={
        'skills':skills.originals()[111],
        'tb':{a:old.original('tb',a,2027) for a in ['fcd','base']},
        'automation':{a:old.original('automation',a,222) for a in ['fcd','base']},
        'claw_window2':{a:old.original('claw',a,111) for a in ['fcd','base']}}
    for domain in sources:
        for seed in SEEDS if domain in ['skills','tb'] else [2029]:
            for arm,source in sources[domain].items():
                name=f'{domain}_{arm}_s{seed}_round621'
                changes=dict(endpoint=ENDPOINT,endpoints=[ENDPOINT],endpoint_caps538={ENDPOINT:12},
                    concurrency=4,live_trial_limit=4,per_backend_live_trial_limit=4,environment_preparation_limit=2,
                    embedding_url='http://127.0.0.1:19851/v1',omni_api_base552='http://127.0.0.1:18912/v1')
                spec=prep.clone(source,name,seed,20000+len(jobs),changes=changes)
                jobs.append(row(Path(spec['folder']),domain,arm,'new_seed',1 if domain in ['skills','tb'] else 2))
    for j in read(skills.C/'registration.json')['jobs']:
        if j['domain']=='claw' and j['stage'] in ['confirmation','matched_ablation']:
            jobs.append(row(Path(j['folder']),'claw_selective',j.get('variant','candidate'),'continuation',3))
    write(D/'registration.json',dict(jobs=jobs))


def launch_service(name,command,extra=None):
    state=D/(name+'_supervisor.json')
    if alive(read(state).get('supervisor_pid',0)):return
    env=environment();env.update(extra or {})
    with (D/(name+'.log')).open('ab') as log:
        subprocess.Popen([str(PY),str(R/'scripts/process_supervisor_round457.py'),'--state',str(state),'--',*map(str,command)],
            cwd=R,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)


def reopen(j):
    folder=Path(j['folder'])
    with (folder/'coordinator.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        spec=read(Path(j['spec']))
        workers=j.get('repair_concurrency622',4)
        spec.update(endpoint=ENDPOINT,endpoints=[ENDPOINT],endpoint_caps538={ENDPOINT:12},
            concurrency=workers,live_trial_limit=workers,per_backend_live_trial_limit=workers,environment_preparation_limit=min(2,workers))
        if j['benchmark']=='terminalbench':
            attempts={}
            for r in read(folder/'terminal_manifest.json').get('rows',[]):attempts[r['task']]=attempts.get(r['task'],0)+1
            spec['attempt_limit']=max([spec.get('attempt_limit',3)]+[n+2 for n in attempts.values()])
        manifest=read(folder/'manifest.json')
        if j['benchmark']=='skillsbench' and manifest:
            for r in manifest['rows']:
                if not r.get('valid'):r.update(phase='queued',error=None,attempt_limit=len(r.get('attempts',[]))+2)
            write(folder/'manifest.json',manifest)
        write(Path(j['spec']),spec)


def summary(jobs):
    result={}
    for domain in ['skills','tb','automation','claw_window2']:
        selected=[j for j in jobs if j['domain']==domain and j['stage']=='new_seed']
        values={a:{j['seed']:score_rows(j) for j in selected if j['arm']==a} for a in ['fcd','base']}
        complete=bool(selected) and all(len(score_rows(j))==j['planned'] for j in selected)
        result[domain]=dict(complete=complete,comparison=paired(values['fcd'],values['base']) if complete else None,
            by_seed=[dict(seed=j['seed'],arm=j['arm'],completed=len(score_rows(j)),planned=j['planned']) for j in selected])
    write(D/'new_seed_results.json',dict(at=time.time(),benchmarks=result))


def main():
    prepare();protocol=read(D/'protocol.json');deadline=protocol['deadline_epoch'];cutover=protocol['local_cutover_epoch']
    stopping=False
    def stop(*_):
        nonlocal stopping
        stopping=True
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    with (D/'service.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        last_analysis=0
        while not stopping and (protocol.get('continue_until_user_stop') or time.time()<deadline):
            launch_service('skills_assets',[PY,R/'scripts/skills_runtime_proxy_round408.py','--port','18849'])
            launch_service('pool',[PY,'-u','-m','scripts.seed_pool_round621'])
            if time.time()>=cutover:
                launch_service('local_model',read(skills.C/'local_model_launch.json')['command'],
                    dict(CUDA_VISIBLE_DEVICES='0,1,2,3,4,5,6,7',SGLANG_DISABLE_CUDNN_CHECK='1',SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK='0',
                        TOKENIZERS_PARALLELISM='false',PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'))
                launch_service('audio',[R/'artifacts/gemma_audio_round421_20261030/env/bin/python',R/'scripts/serve_gemma_audio_round552.py'],
                    dict(CUDA_VISIBLE_DEVICES='7',GEMMA_MEMORY_FRACTION='.23',GEMMA_RUN_DIR=str(D/'gemma'),TOKENIZERS_PARALLELISM='false'))
            jobs=read(D/'registration.json')['jobs'];now=time.time();state=read(D/'job_history.json')
            from scripts.prepare_matched_repair_round622 import advance
            advance(jobs)
            active={j['id'] for j in jobs if alive(read(Path(j['folder'])/'supervisor.json').get('supervisor_pid',0))}
            counts={j['id']:len(score_rows(j)) for j in jobs}
            pool=read(D/'pool/status.json');ready=sum(bool(r.get('ready')) for r in pool.get('nodes',{}).values()) if now-pool.get('at',0)<90 else 0
            remote=pool.get('nodes',{}).get('http://109.22.128.142:18600',{})
            if now<cutover and pool.get('nodes') and not remote.get('ready') and not pool.get('local_failover621') and not (D/'failover_activation.json').exists():
                # Upgrade the existing pool only if its remote node fails.
                # A healthy pool keeps all in-flight generations undisturbed.
                pid=read(D/'pool_supervisor.json').get('supervisor_pid',0)
                if alive(pid):os.kill(pid,signal.SIGTERM)
                write(D/'failover_activation.json',dict(at=now,action='Reload pool with immediate shared-local fallback; preserve benchmark workers and results.'))
            eligible=[]
            for j in jobs:
                f=Path(j['folder']);h=state.get(j['id'],{})
                if j['id'] in active or counts[j['id']]>=j['planned'] or (f/'stop_experiment_round532.json').exists() or (f/'pause_experiment612.json').exists():continue
                if j['stage']=='continuation' and now<cutover:continue
                if h.get('launches',0)>=3 or now<h.get('retry_at',0):continue
                eligible.append(j)
            eligible.sort(key=lambda j:(j['priority'],j['seed'],j['domain'],j['arm']))
            # Hide VM/tool latency while the inference pool enforces physical capacity.
            max_jobs=16 if any(j['stage'].startswith('repair_') for j in jobs) else 8+4*(ready>1)
            capacity=max(0,max_jobs-sum(j['id'] in active for j in jobs if j['stage']!='continuation')) if ready else 0
            if not protocol.get('continue_until_user_stop') and deadline-now<1800:capacity=0
            for j in eligible[:capacity]:
                try:reopen(j)
                except BlockingIOError:continue
                f=Path(j['folder']);spec=read(Path(j['spec']))
                runner=spec.get('runner_script') or ('run_priority_job_round615.py' if spec.get('selective_feedback615') else 'run_priority_job_round593.py')
                with (f/'dispatch.log').open('ab') as log:
                    child=subprocess.Popen([str(PY),str(R/'scripts/process_supervisor_round457.py'),'--state',str(f/'supervisor.json'),'--',
                        str(PY),str(R/'scripts'/runner),'--job',j['spec']],cwd=R,env=environment(),stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
                previous=state.get(j['id'],{})
                state[j['id']]=dict(launches=previous.get('launches',0)+1,retry_at=now+300,last_launch=now,supervisor_pid=child.pid)
                active.add(j['id'])
            write(D/'job_history.json',state)
            write(D/'status.json',dict(at=now,deadline_epoch=None if protocol.get('continue_until_user_stop') else deadline,
                continue_until_user_stop=bool(protocol.get('continue_until_user_stop')),manager_pid=os.getpid(),ready_nodes=ready,
                jobs=[dict(j,completed=counts[j['id']],running=j['id'] in active) for j in jobs],pool=pool))
            if now-last_analysis>=600:
                summary(jobs);analyze();last_analysis=now
            # Reap completed direct child supervisors without touching active workers.
            while True:
                try:
                    pid,_=os.waitpid(-1,os.WNOHANG)
                    if not pid:break
                except ChildProcessError:break
            time.sleep(30)
        jobs=read(D/'registration.json')['jobs']
        for j in jobs:
            h=read(D/'job_history.json').get(j['id'],{});pid=h.get('supervisor_pid',0)
            if alive(pid):os.kill(pid,signal.SIGTERM)
        for name in ['pool','local_model','audio','skills_assets']:
            pid=read(D/(name+'_supervisor.json')).get('supervisor_pid',0)
            if alive(pid):os.kill(pid,signal.SIGTERM)
        summary(jobs);analyze()
        write(D/'finished.json',dict(at=time.time(),reason='requested_stop' if stopping else 'fixed_twelve_hour_deadline'))


if __name__=='__main__':main()
