"""Matched native AutomationBench search, preserving Skills compute lanes."""
import argparse
import copy
from dataclasses import asdict
import fcntl
import json
import os
from pathlib import Path
import random
import shutil
import socket
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.queue_skills_tuning_round416 import read,write,environment
from power_agent.automationbench_feedback_round468 import CONFIGS,ablation
RUN=ROOT/'artifacts/automationbench_search_round468_20261101'
BASE=ROOT/'artifacts/automationbench_round439_20261031/base/selected_results.json'
OLD=ROOT/'artifacts/automationbench_main_revision_round442_20261031/main_v2'
PY=ROOT/'artifacts/clawarena_team_env_round305/bin/python'
OFFICIAL='/cpfs01/pnx/miniconda3/bin/python3.13'
BENCH=Path('/cpfs01/pnx/co-harness/HarnessForge/external/automationbench-v1.0.6')
MODES=['no_error','no_loop','no_adaptive','temperature_only','presence_only']


def prepare():
    if (RUN/'registration.json').exists():return
    RUN.mkdir(parents=True,exist_ok=True)
    inventory=read(ROOT/'artifacts/automationbench_round439_20261031/inventory.json')
    write(RUN/'inventory.json',inventory)
    canonical=[t['name'] for t in inventory['tasks']]
    phases={s:[] for s in ['pilot','confirmation','full']}
    for domain in inventory['domains']:
        names=sorted(n for n in canonical if n.startswith(domain+'.'))
        random.Random(468).shuffle(names)
        phases['pilot']+=names[:6];phases['confirmation']+=names[6:12];phases['full']+=names[12:]
    assert [len(phases[s]) for s in phases]==[36,36,528]
    assert len(set().union(*(set(t) for t in phases.values())))==600
    source=RUN/'source/gateway_source'
    shutil.copytree(ROOT/'artifacts/eight_node_round428_20261030/source/gateway_source',source,
        symlinks=True,ignore=shutil.ignore_patterns('__pycache__','*.log'))
    for name in ['automationbench_feedback_round468.py','automationbench_adaptation_round442.py']:
        shutil.copyfile(ROOT/'power_agent'/name,source/'power_agent'/name)
    (RUN/'request_slots').mkdir(exist_ok=True)
    from power_agent.progress_sampling_round355 import Recipe
    ordinary=asdict(Recipe(errors=True,loops=True,adaptive=True,window=2,
        thought_temperature=.6,action_temperature=.6,thought_presence=0.,action_presence=0.,
        feedback_mode='typed',action_mode='base'))
    jobs=[]
    variants=[(name,'candidate',name,None,config) for name,config in CONFIGS.items()]
    variants += [('static08','common',None,None,None),('old442','common',None,None,None)]
    for owner,config in CONFIGS.items():
        variants += [(owner+'_'+mode,'ablation',owner,mode,ablation(config,mode)) for mode in MODES]
    for phase,tasks in phases.items():
        for name,role,owner,mode,config in variants:
            folder=RUN/'arms'/name/phase;folder.mkdir(parents=True,exist_ok=True)
            job=dict(id=f'automation_{name}_{phase}_s111',benchmark='skillsbench',
                evaluation_benchmark='automationbench',policy=name,seed=111,tasks=canonical,
                shared_physical_slots=True,progress_profile=copy.deepcopy(ordinary))
            if config:job['automation468']=config
            elif name=='static08':
                job['progress_profile'].update(errors=False,loops=False,adaptive=False,
                    thought_temperature=.8,action_temperature=.8)
            elif name=='old442':
                job=copy.deepcopy(read(OLD/'job.json'));job['id']=f'automation_old442_{phase}_s111'
            write(folder/'job.json',job)
            jobs.append(dict(id=job['id'],name=name,role=role,owner=owner,mode=mode,phase=phase,
                tasks=tasks,planned=len(tasks),folder=str(folder),port=29620+len(jobs)))
    write(RUN/'registration.json',dict(at=time.time(),jobs=jobs,candidates=list(CONFIGS),phases=phases,
        model='Qwen/Qwen3.5-35B-A3B',seed=111,admission_deadline=time.time()+48*3600,
        protocol='Six frozen feedback candidates; clean path exactly base .6/0. '
        'Nested public API400/422 parameter failures cool actions;401/403/404 logical failures '
        'and consecutive identical action/results widen thought only.429/5xx do not heat sampling. '
        'No new tools, prompts, verifier, hidden outcomes or repeated best-of sampling. '
        'Official api toolset, max50 steps and native generation budgets unchanged. '
        'Reuse existing600 base outcomes and matching old442 outcomes; fill missing controls only. '
        'Deterministic domain-stratified36 development,36 disjoint confirmation,528 remaining. '
        'All existing task results are public research data; confirmation is disjoint from this new pilot, '
        'not a claim of globally unseen benchmark tasks. '
        'At most two pilot candidates exceeding base/static08/old442 on strict passes and not worse mean '
        'enter five matched ablations. Promote only when mean exceeds every ablation and strict passes '
        'do not decrease; repeat gates on confirmation before full completion. '
        'Four physical calls globally, existing baseline-only capped lanes, max3 official groups; '
        'no Skills lane, no AgentBay VM allocations, and no changes to running Skills tasks.'))


def scores(job):
    selected={}
    if job['name']=='old442':
        selected.update({t['name']:dict(score=t['score'],passed=t['passed'],source='reused_old442')
                         for t in read(OLD/'selected_results.json').get('tasks',[])})
    folder=Path(job['folder'])
    for path in sorted(folder.glob('attempt*.completed.jsonl')):
        for line in path.read_text().splitlines(keepends=True):
            if not line.endswith('\n'):continue
            raw=json.loads(line);info=raw.get('info') or {}
            if isinstance(info,str):info=json.loads(info)
            if raw.get('error') or (raw.get('_debug') or {}).get('errors'):continue
            name=info['task_name']
            metrics=raw.get('metrics') or {}
            strict=metrics.get('task_completed_correctly',raw.get('task_completed_correctly'))
            selected.setdefault(name,dict(score=float(raw['reward']),
                passed=bool(strict) if strict is not None else raw['reward']==1.,source=str(path)))
    return {t:v for t,v in selected.items() if t in job['tasks']}


def compare(candidate,control,tasks):
    shared=sorted(set(tasks)&candidate.keys()&control.keys())
    n=len(shared)
    if not n:return dict(n=0,complete=False)
    a=sum(candidate[t]['passed'] for t in shared);b=sum(control[t]['passed'] for t in shared)
    delta=sum(candidate[t]['score']-control[t]['score'] for t in shared)/n
    return dict(n=n,complete=n==len(tasks),candidate_passed=a,control_passed=b,
                mean_delta=delta,strictly_more_passes=a>b,no_fewer_passes=a>=b)


def report(reg):
    jobs=reg['jobs'];values={j['id']:scores(j) for j in jobs}
    base={t['name']:t for t in read(BASE)['tasks']};selections=[];gates={};rows=[]
    for phase in ['pilot','confirmation','full']:
        block=[j for j in jobs if j['phase']==phase];tasks=reg['phases'][phase]
        common=[j for j in block if j['role']=='common'];candidates=[j for j in block if j['role']=='candidate']
        all_pilot_done=all(len(values[j['id']])==j['planned'] for j in common+candidates)
        eligible=[]
        for j in candidates:
            result=values[j['id']]
            checks=[dict(control='base',**compare(result,base,tasks))]+[
                dict(control=b['name'],**compare(result,values[b['id']],tasks)) for b in common]
            success=all(c.get('complete') and c['strictly_more_passes'] and c['mean_delta']>=0 for c in checks)
            if success:eligible.append(j)
            own=[b for b in block if b['role']=='ablation' and b['owner']==j['name']]
            ablations=[dict(control=b['name'],**compare(result,values[b['id']],tasks)) for b in own]
            gates[j['name']+'_'+phase]=dict(phase=phase,name=j['name'],common=checks,ablations=ablations,
                passed=success and all(c.get('complete') and c['no_fewer_passes'] and c['mean_delta']>0 for c in ablations))
        if phase=='pilot' and all_pilot_done:
            eligible.sort(key=lambda j:(-sum(t['passed'] for t in values[j['id']].values()),
                                         -sum(t['score'] for t in values[j['id']].values())))
            selections=[j['name'] for j in eligible[:2]]
    for j in jobs:
        s=values[j['id']];rows.append(dict(id=j['id'],name=j['name'],role=j['role'],phase=j['phase'],
            completed=len(s),planned=j['planned'],passed=sum(t['passed'] for t in s.values()),
            mean=sum(t['score'] for t in s.values())/len(s) if s else None))
    write(RUN/'summary.json',dict(at=time.time(),selected=selections,results=rows,
        qualified=[g['name'] for g in gates.values() if g['phase']=='confirmation' and g['passed']]))
    write(RUN/'gates.json',gates)
    return values,selections,gates


def launch(job,pending,attempt):
    folder=Path(job['folder']);env=environment()
    from scripts.run_research_supplement_round326 import environment as gateway_environment
    env.update(gateway_environment(folder))
    ports=[p for p in range(31800,31816,2) if p!=31802];offset=job['port']%len(ports)
    ports=ports[offset:]+ports[:offset]
    endpoints=[f'http://109.22.117.207:{p}' for p in ports]
    # Baseline lanes are normally local-only; expose them through a dedicated
    # byte-preserving bridge, never through an uncapped model endpoint.
    endpoints=[url.replace(':318',':284') for url in endpoints]
    env.update(RESEARCH_GATEWAY_PORT=str(job['port']),QWEN36_PRIMARY_BACKEND=endpoints[0],
        QWEN36_BACKENDS=','.join(endpoints),SKILLSBENCH_BACKEND_ALLOWLIST=','.join(endpoints),
        SKILLSBENCH_REQUIRE_READY_PRIMARY='0',SKILLSBENCH_CONCURRENCY_PER_ARM=str(job.get('concurrency',4)),
        SKILLSBENCH_CONCURRENCY_PER_BACKEND=str(job.get('concurrency',4)),AUTOMATION_ELASTIC_POOL_ROUND441='0')
    with (folder/'gateway.log').open('a') as log:
        gateway=subprocess.Popen([str(PY),'-u',str(ROOT/'scripts/automationbench_gateway_round468.py')],
            cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log)
    try:
        import httpx
        for _ in range(90):
            if gateway.poll() is not None:raise RuntimeError('Gateway exited; inspect '+str(folder/'gateway.log'))
            try:
                if httpx.get(f'http://127.0.0.1:{job["port"]}/health',trust_env=False,timeout=2).status_code==200:break
            except httpx.HTTPError:pass
            time.sleep(.5)
        else:raise RuntimeError('Automation gateway startup timed out')
        official=dict(env,PYTHONPATH=':'.join([str(BENCH/'.venv/lib/python3.13/site-packages'),str(BENCH),str(ROOT)]),OPENAI_API_KEY='EMPTY')
        output=folder/f'attempt{attempt}.json'
        with (folder/f'attempt{attempt}.log').open('a') as log:
            child=subprocess.Popen([OFFICIAL,'-u',str(ROOT/'scripts/run_automationbench_round439.py'),
                '--model','Qwen/Qwen3.5-35B-A3B','--base-url',f'http://127.0.0.1:{job["port"]}/thought05/automationbench/v1',
                '--api-key','EMPTY','--toolset','api','--domains','all','--tasks',','.join(pending),
                '--max-steps','50','--max-concurrent',str(job.get('concurrency',4)),'--save-every','1','--export-json',str(output)],
                cwd=ROOT,env=official,stdin=subprocess.DEVNULL,stdout=log,stderr=log)
        return gateway,child
    except BaseException:
        gateway.terminate();gateway.wait(timeout=30);raise


def main():
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');args=p.parse_args()
    if args.prepare:prepare();return
    reg=read(RUN/'registration.json');active={};attempts={};errors={}
    with (RUN/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            for name,(gateway,child,job) in list(active.items()):
                if child.poll() is not None:
                    gateway.terminate();gateway.wait(timeout=30)
                    if child.returncode:errors[name]=dict(code=child.returncode,at=time.time())
                    del active[name]
            values,selected,gates=report(reg)
            for job in reg['jobs']:
                if len(active)>=8:break
                name=job['id']
                if name in active or len(values[name])==job['planned'] or attempts.get(name,0)>=2:continue
                if time.time()>reg['admission_deadline']:continue
                if job['role']=='ablation' and job['owner'] not in selected:continue
                if job['phase']!='pilot':
                    prior='pilot' if job['phase']=='confirmation' else 'confirmation'
                    owner=job['owner'] or job['name']
                    if job['role']=='common':
                        if not any(g['phase']==prior and g['passed'] for g in gates.values()):continue
                    elif not gates.get(owner+'_'+prior,{}).get('passed'):continue
                pending=[t for t in job['tasks'] if t not in values[name]]
                attempts[name]=attempts.get(name,0)+1
                try:
                    gateway,child=launch(job,pending,attempts[name]);active[name]=(gateway,child,job)
                except Exception as e:errors[name]=dict(error=str(e),at=time.time())
            write(RUN/'status.json',dict(at=time.time(),host=socket.gethostname(),
                active={n:dict(gateway=g.pid,evaluation=c.pid) for n,(g,c,_) in active.items()},
                attempts=attempts,errors=errors,physical_cap=24,lanes='baseline only',skills_tasks_untouched=True))
            pilot=[j for j in reg['jobs'] if j['phase']=='pilot' and j['role']!='ablation']
            if not active and all(len(values[j['id']])==j['planned'] for j in pilot) and not selected:break
            if not active and time.time()>reg['admission_deadline']:break
            time.sleep(20)


if __name__=='__main__':main()
