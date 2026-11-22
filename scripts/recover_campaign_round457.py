"""Resume the existing three campaigns and report controller/resource health."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.queue_skills_tuning_round416 import environment, read, write
from scripts.process_supervisor_round457 import processes

RUN=ROOT/'artifacts/recovery_round457_20261101'
PY=ROOT/'artifacts/clawarena_team_env_round305/bin/python'


def gates():
    window=ROOT/'artifacts/experiment_window_round455_20261031'
    reg=read(window/'registration.json')
    for job in reg['jobs']:
        phase=job.get('research_phase')
        if phase not in ('pilot','confirmation'):
            continue
        protocol=read(Path(job['research_protocol']))
        destination=Path(job['research_protocol']).parent/job['research_policy']/(phase+'_gate.json')
        if destination.exists():
            continue
        def valid(folder):
            return {r['task']:r for r in read(Path(folder)/'manifest.json').get('rows',[]) if r.get('valid')}
        candidate=valid(job['folder'])
        tasks=protocol[phase]
        if not set(tasks)<=candidate.keys():
            continue
        controls={name:valid(folder) for name,folder in protocol['controls'].items()}
        if any(not set(tasks)<=r.keys() for r in controls.values()):
            continue
        def stats(rows):
            return dict(passed=sum(rows[t]['reward']==1 for t in tasks),mean=sum(rows[t]['reward'] for t in tasks)/len(tasks))
        result={name:stats(rows) for name,rows in dict(candidate=candidate,**controls).items()}
        c=result['candidate']
        promote=all(c['passed']>result[name]['passed'] and c['mean']>=result[name]['mean'] for name in controls)
        write(destination,dict(at=time.time(),decision='promote' if promote else 'reject',tasks=len(tasks),stats=result,
            protocol=job['research_protocol'],phase=phase,exploratory=True))


def main():
    env=environment()
    env.update(POWER_RESUME_ROUND457='1',POWER_MAX_HOST_THREADS='6000',TOKIO_WORKER_THREADS='1')
    specs={
        'qwen35':['queue_eight_node_round428.py'],
        'qwen36_and_pilots':['queue_experiments_round455.py'],
        'glm':['queue_glm_benchmarks_round403.py','--run'],
        'load':['monitor_ten_node_round447.py'],
    }
    children={};starts={};exits={}
    while True:
        for name,child in list(children.items()):
            code=child.poll()
            if code is not None:
                exits[name]=dict(at=time.time(),code=code)
                children.pop(name)
        for name,args in specs.items():
            if name in children or starts.get(name,0)>=3:
                continue
            if name in exits and (exits[name]['code']==0 or time.time()-exits[name]['at']<120):
                continue
            with (RUN/(name+'.log')).open('a') as log:
                child=subprocess.Popen([str(PY),'-u',str(ROOT/'scripts'/args[0]),*args[1:]],cwd=ROOT,env=env,
                    stdin=subprocess.DEVNULL,stdout=log,stderr=log)
            children[name]=child;starts[name]=starts.get(name,0)+1
        gates()
        rows=processes()
        write(RUN/'status.json',dict(at=time.time(),host=os.uname().nodename,pid=os.getpid(),
            controllers={k:v.pid for k,v in children.items()},starts=starts,exits=exits,
            host_processes=len(rows),host_threads=sum(r[2] for r in rows.values()),
            host_zombies=sum(r[1]=='Z' for r in rows.values()),thread_admission_limit=6000))
        time.sleep(15)


if __name__=='__main__':
    main()
