"""Unblock Claw with approved local audio, without restarting active Auto jobs."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time
import urllib.request

R=Path('/cpfs01/pnx/power_agent')
D=R/'artifacts/qwen35_remote_only_round592_20261114'
PY=R/'artifacts/clawarena_team_env_round305/bin/python'


def read(p):
    return json.loads(p.read_text()) if p.exists() else {}


def alive(pid):
    try:return Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[0]!='Z'
    except (FileNotFoundError,ProcessLookupError):return False


def main():
    from scripts.queue_paper_gaps_round579 import progress
    jobs=[j for j in read(D/'registration.json')['jobs'] if j['benchmark']=='clawarena_audio']
    env={k:v for k,v in os.environ.items() if k.lower() not in ('http_proxy','https_proxy','all_proxy')}
    env.update(PYTHONPATH=str(R),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',AGENTBAY_LOG_LEVEL='CRITICAL')
    children={};starts={};retry_after={}
    with (D/'claw_audio_queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            for n,p in list(children.items()):
                if p.poll() is not None:p.wait();del children[n];retry_after[n]=time.time()+30
            service=read(D/'local_audio_service.json')
            assert service.get('user_authorized_local_gemma')
            endpoint=service['endpoint'];healthy=False
            try:
                op=urllib.request.build_opener(urllib.request.ProxyHandler({}))
                with op.open(endpoint+'/models',timeout=4) as response:
                    healthy=any(x['id']==service['model'] for x in json.load(response)['data'])
            except (OSError,ValueError):pass
            pool=read(D/'pool/status.json')
            remote_ready=time.time()-pool.get('at',0)<30 and any(x['ready'] for x in pool.get('nodes',{}).values())
            auto_running=sum(x['benchmark']=='automationbench' and x['phase']=='running' for x in read(D/'status.json').get('jobs',[]))
            limit=2 if auto_running else 4
            rows=[]
            for j in jobs:
                n=j['id'];f=Path(j['folder']);count=progress(j)
                external=alive(read(f/'supervisor.json').get('supervisor_pid',0)) and n not in children
                phase='complete' if count>=40 else 'running' if n in children or external else 'queued'
                if phase=='queued' and healthy and remote_ready and len(children)<limit and starts.get(n,0)<3 and time.time()>=retry_after.get(n,0):
                    spec=read(Path(j['spec']));spec['omni_api_base552']=endpoint
                    Path(j['spec']).write_text(json.dumps(spec,indent=2))
                    with (f/'dispatch.log').open('ab') as log:
                        children[n]=subprocess.Popen([str(PY),str(R/'scripts/process_supervisor_round457.py'),
                            '--state',str(f/'supervisor.json'),'--',str(PY),str(R/'scripts/run_paper_gap_job_round579.py'),'--job',j['spec']],
                            cwd=R,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log)
                    starts[n]=starts.get(n,0)+1;phase='running'
                if phase=='queued' and starts.get(n,0)>=3:phase='needs_attention'
                rows.append(dict(id=n,completed=count,planned=40,phase=phase,starts=starts.get(n,0)))
            value=dict(at=time.time(),gemma_endpoint=endpoint,gemma_ready=healthy,qwen_remote_only=True,local_qwen_fallback=False,jobs=rows)
            p=D/'claw_audio_status.json';t=p.with_name(f'{p.name}.{os.getpid()}.tmp');t.write_text(json.dumps(value,indent=2));t.replace(p)
            if all(x['phase'] in ('complete','needs_attention') for x in rows):break
            time.sleep(15)


if __name__=='__main__':main()
