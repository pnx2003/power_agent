"""Independent fifteen-hour lanes; local work waits for both primary evaluations."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.request

R=Path('/cpfs01/pnx/power_agent')
sys.path.insert(0,str(R))
from scripts.prepare_paper_gaps_round579 import prepare,read,write,D,MAIN
from scripts.assess_automation_tuning_round493 import outcomes

PY=R/'artifacts/clawarena_team_env_round305/bin/python'
OP=urllib.request.build_opener(urllib.request.ProxyHandler({}))


def alive(pid):
    try:return Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[0]!='Z'
    except FileNotFoundError:return False


def primary_ready():
    reg=read(MAIN/'registration.json')
    for job in reg['jobs']:
        f=Path(job['folder'])
        n=sum(bool(x.get('valid')) and x.get('reward') is not None for x in read(f/'manifest.json').get('rows',[])) if job['benchmark']=='skillsbench' else len(outcomes(f))
        if n<job['planned']:
            state=read(f/'supervisor.json')
            if job['planned']-n>=5 or alive(state.get('supervisor_pid',0)):return False
    return True


def healthy(endpoint):
    try:
        with OP.open(endpoint+'/v1/models',timeout=4) as response:
            return any(x['id']=='Qwen/Qwen3.5-35B-A3B' for x in json.load(response)['data'])
    except (OSError,ValueError):return False


def progress(item):
    f=Path(item['folder'])
    if item['benchmark']=='terminalbench':return len(read(f/'terminal_scores.json').get('scores',{}))
    if item['benchmark']=='skillsbench':return sum(bool(x.get('valid')) and x.get('reward') is not None for x in read(f/'manifest.json').get('rows',[]))
    import clawarena_team.scoring.report as report
    rows,_=report.collect_scenario_metadata([f/'runs'])
    root=R/'third_party/ClawArena/ClawArena-Team/data/clawarena-team/scenarios'
    rows=[x for x in rows if x.get('finished_at') and {r['id'] for r in x.get('rounds',[])}=={r['id'] for r in read(root/x['scenario_id']/'questions.json')}]
    if rows:
        value,_=report.build_run_report(item['id'],rows);write(f/'report.json',value)
    return len({x['scenario_id'] for x in rows})


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--lane',choices=['local','remote'],required=True);args=parser.parse_args()
    reg=prepare();lane=args.lane;state_dir=D/lane;state_dir.mkdir(exist_ok=True)
    environment={k:v for k,v in os.environ.items() if k.lower() not in ('http_proxy','https_proxy','all_proxy')}
    environment.update(PYTHONPATH=str(R)+':/cpfs01/pnx/terminal-bench-2-1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',AGENTBAY_LOG_LEVEL='CRITICAL',LITELLM_LOCAL_MODEL_COST_MAP='True')
    children={};starts={};last_count={};stalls={};retry_after={};began=None;deadline=None;bridge=None
    window=read(state_dir/'window.json')
    if window:
        began=window['started_at'];deadline=window['admission_deadline']
    with (state_dir/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if lane=='remote':
            environment['POWER_REMOTE_UPSTREAM']=reg['remote_endpoint']
            with (state_dir/'bridge.log').open('ab') as log:
                bridge=subprocess.Popen([str(PY),str(reg.get('bridge_script',R/'scripts/qwen35_remote_bridge_round579.py'))],cwd=R,env=environment,stdin=subprocess.DEVNULL,stdout=log,stderr=log)
        jobs=sorted([j for j in reg['jobs'] if j['lane']==lane],key=lambda x:x['priority'])
        while True:
            gate=lane=='remote' or primary_ready()
            model_ready=gate and healthy(reg['remote_endpoint'] if lane=='remote' else 'http://109.22.117.207:18610')
            if model_ready and began is None:
                began=time.time();deadline=began+reg['hours_per_lane']*3600
                write(state_dir/'window.json',dict(started_at=began,admission_deadline=deadline,hours=reg['hours_per_lane']))
            for key,child in list(children.items()):
                if child.poll() is not None:
                    child.wait();del children[key]
                    item=next(x for x in jobs if x['id']==key);n=progress(item)
                    stalls[key]=stalls.get(key,0)+1 if n==last_count.get(key,0) else 0
                    retry_after[key]=time.time()+30
            external={j['id'] for j in jobs if j['id'] not in children and
                      alive(read(Path(j['folder'])/'supervisor.json').get('supervisor_pid',0))}
            used=sum(j['slots'] for j in jobs if j['id'] in children or j['id'] in external)
            rows=[]
            for item in jobs:
                key=item['id'];f=Path(item['folder']);n=progress(item)
                expired=deadline is not None and time.time()>=deadline
                if expired and item['benchmark']=='skillsbench':
                    write(f/'stop_new_tasks_round433.json',dict(at=time.time(),owner='paper_queue579',reason='Fifteen-hour admission window ended'))
                if n<item['planned'] and key not in children and key not in external and model_ready and not expired and used+item['slots']<=reg.get('logical_slots_cap',12) and stalls.get(key,0)<3 and time.time()>=retry_after.get(key,0):
                    job=read(Path(item['spec']));job['admission_deadline_epoch579']=deadline
                    if item['benchmark']=='terminalbench' and n==0:job['tasks']=job['seed_tasks'][:1]
                    elif item['benchmark']=='terminalbench':job['tasks']=list(job['seed_tasks'])
                    write(Path(item['spec']),job)
                    with (f/'dispatch.log').open('ab') as log:
                        children[key]=subprocess.Popen([str(PY),str(R/'scripts/process_supervisor_round457.py'),'--state',str(f/'supervisor.json'),'--',str(PY),str(R/'scripts/run_paper_gap_job_round579.py'),'--job',item['spec']],cwd=R,env=environment,stdin=subprocess.DEVNULL,stdout=log,stderr=log)
                    starts[key]=starts.get(key,0)+1;last_count[key]=n;used+=item['slots']
                phase='complete' if n>=item['planned'] else 'running' if key in children or key in external else 'waiting_for_primary' if not gate else 'window_closed' if expired else 'needs_attention' if stalls.get(key,0)>=3 else 'queued' if model_ready else 'waiting_for_service'
                rows.append(dict(id=key,benchmark=item['benchmark'],method=item['method'],completed=n,planned=item['planned'],phase=phase,starts=starts.get(key,0)))
            write(state_dir/'status.json',dict(at=time.time(),lane=lane,phase='waiting_for_primary' if not gate else 'running',model_ready=model_ready,slots_used=used,slots_cap=reg.get('logical_slots_cap',12),physical_request_cap=reg.get('physical_request_cap',12),started_at=began,admission_deadline=deadline,jobs=rows))
            if all(x['phase']=='complete' for x in rows) or deadline and time.time()>=deadline and not children and not external:break
            if bridge is not None and bridge.poll() is not None:raise RuntimeError('Remote bridge exited')
            time.sleep(20)
        write(state_dir/'terminal.json',dict(at=time.time(),jobs=rows))
        if bridge is not None:bridge.terminate();bridge.wait(timeout=30)


if __name__=='__main__':main()
