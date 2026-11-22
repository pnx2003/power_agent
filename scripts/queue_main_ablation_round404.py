"""Two-node, ablation-first main campaign; ~40h of work per model host.

189 waits for pre-existing experiment coordinators, not persistent GPU services.
Only runtime and completed-unit counts affect scheduling, never reward values.
Essential ablations finish even if the estimate is exceeded. Optional seed
groups start only after every essential ablation is complete and when their
estimated whole group fits the remaining window.
"""
import argparse
import datetime as dt
import fcntl
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import time
import urllib.request

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
RUN=ROOT/'artifacts/main_ablation_round404_20261027'
PYTHON=ROOT/'artifacts/clawarena_team_env_round305/bin/python'
DRIVER=ROOT/'scripts/run_main_ablation_round404.py'
OPENER=urllib.request.build_opener(urllib.request.ProxyHandler({}))
MODES=['temperature_only','presence_only','no_loop','no_adaptive','no_error_trigger']


def read(path):return json.loads(path.read_text()) if path.exists() else {}


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp-'+str(os.getpid()));temp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');temp.replace(path)


def prepare():
    path=RUN/'allocation.json'
    if path.exists():return read(path)
    jobs=[]
    def add(role,benchmark,policy,seed,hours,priority='ablation',group=None,subset=None):
        job=dict(id=f'{benchmark}_{policy}_s{seed}',role=role,benchmark=benchmark,policy=policy,
            seed=seed,estimated_hours=hours,priority=priority,reserve_group=group,
            gateway_port=21100+len(jobs),tasks={'terminalbench':89,'skillsbench':81,'clawarena':19}[benchmark])
        if subset is not None:job.update(task_subset=subset,tasks=len(subset))
        jobs.append(job)
    # All five are independent one-factor changes to the appropriate primary.
    for mode in MODES:add('local','terminalbench',f'ablate_tb_{mode}404',111,6.)
    add('local','clawarena','ablate_claw_no_adaptive404',111,2.7)
    for mode in MODES:
        add('node189','skillsbench',f'ablate_skills_{mode}404',111,5.9)
        if mode!='no_adaptive':add('node189','clawarena',f'ablate_claw_{mode}404',111,2.7)
    # Historical base completion is lower priority than ALL component ablations.
    selected=set(read(ROOT/'artifacts/progress_confirmation_round375_20261025/plan.json')['skills_jobs'][0]['tasks'])
    historical=read(ROOT/'artifacts/skillsbench_official_round312_20261019/manifest.json')
    missing=[r['task'] for r in historical['rows'] if r['arm']=='base' and r['task'] in selected and not r.get('valid')]
    add('local','skillsbench','fixed_base',111,1.,'completion',subset=missing)
    # Predeclared matched seed groups. No half-pair is selected by its scores.
    for role,bench,seed in [('local','clawarena',777),('local','terminalbench',777),
                            ('node189','skillsbench',777),('node189','clawarena',888)]:
        key=f'{bench}_matched_seed{seed}';short={'terminalbench':'tb','skillsbench':'skills','clawarena':'claw'}[bench]
        hours={'terminalbench':6.,'skillsbench':5.9,'clawarena':2.7}[bench]
        for policy in [f'main_{short}404','fixed_base','fixed_explore']:
            add(role,bench,policy,seed,hours,'multiseed',key)
    plan=dict(created=time.time(),target_hours_per_node=40,concurrency_per_model=12,
        budget_clock='starts when node189 existing experiments drain; local starts immediately',
        essential_ablation_groups=15,primary_profiles=dict(terminalbench='round375 typed_adaptive_stall',
            skillsbench='round375 ablate_error_types / expanded unified recovery',
            clawarena='round375 ablate_error_types / expanded unified recovery'),
        existing_complete_tb_ablations=['ablate_error_types','ablate_precision_action'],
        existing_local_work_continues=['Skills typed-family ablation tails; not relabelled as final unified ablations',
            'Skills primary 79/81; no duplicate active task launched'],
        estimates=dict(source='historical TB ~40min/task, Skills ~42min/task; 12 slots plus preparation margin; '
            'Claw unified full19 ~1.91M physical output tokens',
            local_new_essential_hours=32.7,local_existing_tail_allowance_hours=7.,
            node189_new_essential_hours=40.3,uncertainty='typically 30–50h; refresh after actual completed cohorts'),
        priorities=['all component ablations','historical base completion','matched multi-seed reserve groups'],jobs=jobs)
    write(path,plan)
    return plan


def folder(job):return RUN/job['role']/'campaign/jobs'/job['id']


def complete(job):
    if job['benchmark']=='terminalbench':
        scores=read(folder(job)/'terminal_scores.json')
        if scores.get('valid',0)>=job['tasks']:return True
    value=read(folder(job)/'terminal.json')
    return value.get('phase')=='finished' and value.get('completed_units',0)>=job['tasks']


def process_live(pid):
    try:return Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[0]!='Z'
    except (FileNotFoundError,ProcessLookupError):return False


def job_busy(job):
    path=folder(job)/'coordinator.lock'
    if not path.exists():return False
    with path.open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return True
    return False


def existing_experiments():
    found=[]
    pattern=re.compile(r'/(?:queue_[\w]+\.(?:py|sh)|run_[\w]+\.(?:py|sh)|day_queue_round387.py|guard_day_queue_round388.py|fill_qwen_gpu_round398.py|terminal_trial_entry_round335.py)$')
    for p in Path('/proc').glob('[0-9]*/cmdline'):
        try:args=p.read_bytes().split(b'\0')
        except (FileNotFoundError,ProcessLookupError,PermissionError):continue
        if not process_live(int(p.parent.name)):continue
        names=[a.decode(errors='replace') for a in args if a]
        if any('round404' in a for a in names):continue
        matching=[Path(a).name for a in names if pattern.search(a)]
        if matching:found.append(dict(pid=int(p.parent.name),scripts=matching))
    return found


def external_gpu_processes():
    result=subprocess.run(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader,nounits'],
        capture_output=True,text=True,timeout=8)
    found=[]
    for line in result.stdout.splitlines():
        pid=line.split(',',1)[0].strip()
        if not pid.isdigit():continue
        try:args=Path('/proc')/pid/'cmdline';text=args.read_bytes().replace(b'\0',b' ').decode(errors='replace')
        except FileNotFoundError:continue
        if 'sglang' not in text and 'serve_baseline_embeddings' not in text:
            found.append(dict(pid=int(pid),kind='existing_non_sglang_gpu_process'))
    return found


def model_state(endpoint):
    try:
        with OPENER.open(endpoint+'/model_info',timeout=4) as response:info=json.load(response)
        with OPENER.open(endpoint+'/get_load',timeout=4) as response:loads=json.load(response)
        return dict(ready=Path(info.get('model_path','')).name=='Qwen3.5-35B-A3B',
            requests=sum((r.get('num_reqs',0) or 0)+(r.get('num_waiting_reqs',0) or 0) for r in loads))
    except OSError:return dict(ready=False,requests=None)


def environment(role):
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
        TOKENIZERS_PARALLELISM='false',RAYON_NUM_THREADS='1',LITELLM_LOCAL_MODEL_COST_MAP='True',
        AGENTBAY_KEY_IDS='9a2e2d,94825e,f16e72' if role=='local' else '600b0c,580916,798cc7',
        AGENTBAY_KEY_SOFT_CAP='64',SKILLSBENCH_VM_PREPARATIONS='2')
    for k in list(env):
        if k.lower() in ['http_proxy','https_proxy','all_proxy']:env.pop(k)
    return env


def command(job,endpoint,prepare_only=False):
    return [str(PYTHON),'-u',str(DRIVER),'--model','Qwen/Qwen3.5-35B-A3B',
        '--run-dir',str(RUN/job['role']/'campaign'),'--benchmark',job['benchmark'],
        '--policy',job['policy'],'--seed',str(job['seed']),'--endpoints',endpoint,
        '--concurrency','12','--per-endpoint-cap','12','--gateway-port',str(job['gateway_port'])]+(['--prepare'] if prepare_only else [])


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--role',choices=['local','node189'],required=True)
    parser.add_argument('--endpoint',default='http://127.0.0.1:18600');parser.add_argument('--prepare-only',action='store_true')
    parser.add_argument('--once',action='store_true',help='Inspect readiness without starting experiments')
    args=parser.parse_args();plan=prepare();directory=RUN/args.role;directory.mkdir(parents=True,exist_ok=True)
    jobs=[j for j in plan['jobs'] if j['role']==args.role]
    if args.prepare_only:
        print(json.dumps(dict(role=args.role,essential_groups=sum(j['priority']=='ablation' for j in jobs),
            estimated_hours=32.7+7 if args.role=='local' else 40.3,plan=str(RUN/'allocation.json')),ensure_ascii=False));return
    with (directory/'queue.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:print('This node queue already has a coordinator.');return
        env=environment(args.role);state=read(directory/'state.json');started=state.get('started');quiet_since=None
        active=None;current=None;attempts=state.get('attempts',{});approved_groups=set(state.get('approved_groups',[]))
        last_notice=0
        # Only adopt a matching runner on this same machine.
        old=state.get('active') or {};pid=old.get('pid')
        if pid and state.get('host')==socket.gethostname() and process_live(pid):
            argv=Path(f'/proc/{pid}/cmdline').read_bytes()
            if str(DRIVER).encode() in argv:
                current=next(j for j in jobs if j['id']==old['id']);active=pid
        if active is None:
            # Recover a runner launched immediately before a coordinator exit,
            # even if its state-file rename had not completed yet.
            for proc in Path('/proc').glob('[0-9]*/cmdline'):
                try:argv=[a.decode() for a in proc.read_bytes().split(b'\0') if a]
                except (FileNotFoundError,ProcessLookupError,PermissionError,UnicodeDecodeError):continue
                if str(DRIVER) not in argv or str(directory/'campaign') not in argv:continue
                def argument(name):return argv[argv.index(name)+1]
                identifier=f"{argument('--benchmark')}_{argument('--policy')}_s{argument('--seed')}"
                matched=next((j for j in jobs if j['id']==identifier),None)
                if matched is not None and process_live(int(proc.parent.name)):
                    current=matched;active=int(proc.parent.name)
                    attempts[identifier]=max(1,attempts.get(identifier,0))
                    print('Adopted existing runner',identifier,'PID',active,flush=True)
                    break
        while True:
            health=model_state(args.endpoint)
            if started is None and args.role=='node189':
                previous=existing_experiments()
                occupied=bool(previous)
                if occupied or not health['ready']:quiet_since=None
                elif quiet_since is None:quiet_since=time.time()
                ready=not occupied and health['ready']
                if not ready:
                    write(directory/'status.json',dict(at=time.time(),phase='waiting_for_existing_experiments',
                        host=socket.gethostname(),pid=os.getpid(),predecessors=previous,
                        model=health,budget_clock_started=False,quiet_seconds=0 if quiet_since is None else time.time()-quiet_since))
                    if time.time()-last_notice>300:
                        print('Waiting for existing experiments:',len(previous),'controllers,',
                            health.get('requests'),'model requests; 40-hour clock has not started.',flush=True)
                        last_notice=time.time()
                    if args.once:return
                    time.sleep(20);continue
            if started is None:
                started=time.time()
                print('Starting the 40-hour allocation; ablations first, concurrency 12.',flush=True)
            elapsed=(time.time()-started)/3600
            if args.once:
                write(directory/'inspection.json',dict(at=time.time(),model=health,launches=0));return
            if active is not None:
                alive=process_live(active) if isinstance(active,int) else active.poll() is None
                if not alive:
                    print('Batch ended:',current['id'],'complete=',complete(current),flush=True)
                    active=None;current=None
            all_core=[j for j in plan['jobs'] if j['priority']=='ablation']
            all_ablations_done=all(complete(j) for j in all_core)
            own_pending=[j for j in jobs if j['priority']=='ablation' and not complete(j)]
            eligible=own_pending
            if not eligible and all_ablations_done:
                eligible=[j for j in jobs if j['priority']=='completion' and not complete(j)]
                from power_agent.experiment_priority_round428 import seed_admitted
                if not eligible and elapsed<40 and seed_admitted():
                    for group in dict.fromkeys(j['reserve_group'] for j in jobs if j['priority']=='multiseed'):
                        cohort=[j for j in jobs if j['reserve_group']==group and not complete(j)]
                        if cohort and (group in approved_groups or sum(j['estimated_hours'] for j in cohort)<=40-elapsed):
                            approved_groups.add(group);eligible=cohort;break
            waiting=[]
            if active is None and eligible and health['ready']:
                selected=next((j for j in eligible if attempts.get(j['id'],0)<2 and not job_busy(j)),None)
                if selected is not None:
                    attempts[selected['id']]=attempts.get(selected['id'],0)+1
                    job_env=dict(env)
                    if selected.get('task_subset') is not None:
                        subset_path=directory/'historical_base_missing_tasks.json';write(subset_path,selected['task_subset'])
                        job_env['MAIN404_TASK_SUBSET']=str(subset_path)
                    logpath=directory/'logs'/(selected['id']+'.log');logpath.parent.mkdir(parents=True,exist_ok=True)
                    with logpath.open('a') as log:
                        active=subprocess.Popen(command(selected,args.endpoint),cwd=ROOT,env=job_env,
                            stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                    current=selected
                    print('Starting',selected['id'],'attempt',attempts[selected['id']],
                        'tasks',selected['tasks'],'log',str(logpath),flush=True)
            phase='running' if active is not None else 'waiting_for_other_node_ablations'
            if own_pending and active is None and all(attempts.get(j['id'],0)>=2 for j in own_pending):phase='needs_attention'
            if not own_pending and all_ablations_done and not eligible and active is None:phase='finished'
            active_record=dict(id=current['id'],pid=active if isinstance(active,int) else active.pid) if active is not None else None
            state=dict(at=time.time(),host=socket.gethostname(),pid=os.getpid(),started=started,
                active=active_record,attempts=attempts,approved_groups=sorted(approved_groups))
            write(directory/'state.json',state)
            write(directory/'status.json',dict(state,phase=phase,elapsed_hours=elapsed,target_hours=40,
                concurrency=12,model=health,own_ablations_finished=sum(complete(j) for j in jobs if j['priority']=='ablation'),
                own_ablations_planned=sum(j['priority']=='ablation' for j in jobs),
                all_ablations_finished=sum(complete(j) for j in all_core),all_ablations_planned=15,
                pending_ablations=[j['id'] for j in own_pending],multiseed_waits_for_all_ablations=True))
            if all_ablations_done:write(RUN/'all_ablations_complete.json',dict(at=time.time(),completed=15))
            if phase=='finished':return
            time.sleep(20)


if __name__=='__main__':main()
