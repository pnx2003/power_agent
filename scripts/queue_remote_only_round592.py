"""Prioritize the new matched control and run full-roster candidates remotely."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

R=Path('/cpfs01/pnx/power_agent')
D=R/'artifacts/qwen35_remote_only_round592_20261114'
PY=R/'artifacts/clawarena_team_env_round305/bin/python'


def read(p):
    return json.loads(p.read_text()) if p.exists() else {}


def alive(pid):
    try:return Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[0]!='Z'
    except (FileNotFoundError,ProcessLookupError):return False


def write(value):
    t=D/f'status.{os.getpid()}.tmp'
    t.write_text(json.dumps(value,indent=2));t.replace(D/'status.json')


def remote_audio_endpoint():
    local=read(D/'local_audio_service.json')
    authorized=bool(local.get('user_authorized_local_gemma'))
    supplied=local.get('endpoint') if authorized else read(D/'remote_audio_service.json').get('endpoint')
    endpoints=[supplied] if supplied else [f'http://109.22.128.{n}:{port}/v1' for n in (153,155,140,154) for port in (18912,18902)]
    def check(endpoint):
        if not endpoint or (not authorized and ('127.0.0.1' in endpoint or '109.22.117.207' in endpoint)):
            return None
        try:
            op=urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with op.open(endpoint.rstrip('/')+'/models',timeout=2) as response:
                models=json.load(response)['data']
            return endpoint if any('gemma' in x['id'].lower() for x in models) else None
        except (OSError,ValueError,KeyError):return None
    with ThreadPoolExecutor(max_workers=8) as pool:
        return next((x for x in pool.map(check,endpoints) if x),None)


def main():
    from scripts.assess_automation_tuning_round493 import outcomes
    from scripts.queue_paper_gaps_round579 import progress
    jobs=read(D/'registration.json')['jobs']
    def count(j):
        return len(outcomes(Path(j['folder']))) if j['benchmark']=='automationbench' else progress(j)
    env={k:v for k,v in os.environ.items() if k.lower() not in ('http_proxy','https_proxy','all_proxy')}
    env.update(PYTHONPATH=str(R),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',AGENTBAY_LOG_LEVEL='CRITICAL')
    children={};starts={};retry_after={}
    with (D/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            for name,p in list(children.items()):
                if p.poll() is not None:
                    p.wait();del children[name];retry_after[name]=time.time()+30
            pool=read(D/'pool/status.json')
            ready=sum(x.get('ready',False) for x in pool.get('nodes',{}).values()) if time.time()-pool.get('at',0)<30 else 0
            matched_done=count(jobs[0])>=jobs[0]['planned']
            audio=remote_audio_endpoint()
            rows=[];best={}
            for j in jobs:
                name=j['id'];n=count(j)
                external=alive(read(Path(j['folder'])/'supervisor.json').get('supervisor_pid',0)) and name not in children
                phase='complete' if n>=j['planned'] else 'running' if name in children or external else 'queued'
                permitted=j['benchmark']!='clawarena_audio' or bool(audio)
                if phase=='queued' and ready and permitted and len(children)<4 and starts.get(name,0)<3 and time.time()>=retry_after.get(name,0):
                    f=Path(j['folder']);runner='run_paper_gap_job_round579.py' if j['benchmark']=='clawarena_audio' else 'run_experiment_job_round509.py'
                    if j['benchmark']=='clawarena_audio':
                        spec=read(Path(j['spec']));spec['omni_api_base552']=audio
                        Path(j['spec']).write_text(json.dumps(spec,indent=2))
                    with (f/'dispatch.log').open('ab') as log:
                        children[name]=subprocess.Popen([str(PY),str(R/'scripts/process_supervisor_round457.py'),
                            '--state',str(f/'supervisor.json'),'--',str(PY),str(R/'scripts'/runner),'--job',j['spec']],
                            cwd=R,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log)
                    starts[name]=starts.get(name,0)+1;phase='running'
                if phase=='queued' and starts.get(name,0)>=3:phase='needs_attention'
                if phase=='complete':
                    if j['benchmark']=='automationbench':score=sum(x['score'] for x in outcomes(Path(j['folder'])).values())/j['planned']
                    else:score=read(Path(j['folder'])/'report.json')['avg_task_success_rate']
                    if not j['matched_static'] and score>best.get(j['benchmark'],{}).get('score',-1):
                        best[j['benchmark']]=dict(id=name,score=score,folder=j['folder'])
                rows.append(dict(id=name,benchmark=j['benchmark'],completed=n,planned=j['planned'],phase=phase,starts=starts.get(name,0),waiting_for_remote_audio=not permitted))
            write(dict(at=time.time(),remote_only=True,local_fallback=False,remote_ready=ready,jobs=rows,best_completed_candidates=best,
                matched_static_complete=matched_done,remote_audio_endpoint=audio,
                pending_other_models=read(D/'registration.json')['pending_other_models']))
            if all(x['phase'] in ('complete','needs_attention') for x in rows):break
            time.sleep(15)


if __name__=='__main__':main()
