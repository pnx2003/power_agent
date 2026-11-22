"""Ten-minute GPU, model-load and queue-progress observation for six machines."""
import concurrent.futures
import datetime
import json
import os
from pathlib import Path
import statistics
import subprocess
import time
import urllib.request

D=Path('/cpfs01/pnx/power_agent/artifacts/independent_resume_round629_20261122')
M=D/'monitor_10min'
NODES=[('153','dlc7t7q4rswuqxe5','master-0'),('155','dlc7t7q4rswuqxe5','worker-0'),
       ('140','dlc7t7q4rswuqxe5','worker-1'),('154','dlc7t7q4rswuqxe5','worker-2'),
       ('147','dlc1izap6zipsgk5','master-0'),('local',None,None)]


def sample(node):
    name,job,pod=node
    row=dict(node=name,at=time.time())
    command=['nvidia-smi','--query-gpu=index,utilization.gpu,memory.used','--format=csv,noheader,nounits']
    try:
        if job:
            process=subprocess.run(['pai-dsw','connect','exec',job,'-o','json','--pod',job+'-'+pod,
                '--exec-limits','relaxed','--timeout','25s','--',*command],capture_output=True,text=True,timeout=40)
            result=json.loads(process.stdout)
            if result.get('Code')!='Success' or result.get('RemoteExitCode')!=0:
                raise RuntimeError(str(result))
            output=result['Stdout']
        else:
            output=subprocess.run(command,capture_output=True,text=True,timeout=10,check=True).stdout
        values=[[int(v.strip()) for v in line.split(',')] for line in output.splitlines() if line.strip()]
        row.update(gpu_utilization=[v[1] for v in values],gpu_mean=statistics.mean(v[1] for v in values),
            gpu_memory_mib=[v[2] for v in values])
        endpoint='http://127.0.0.1:18610' if name=='local' else f'http://109.22.128.{name}:18600'
        with urllib.request.urlopen(endpoint+'/get_load',timeout=5) as response:
            load=json.load(response)
        row.update(model_running=sum(v.get('num_reqs',0) for v in load),
            model_waiting=sum(v.get('num_waiting_reqs',0) for v in load),
            model_tokens=sum(v.get('num_tokens',0) for v in load))
        status=json.loads((D/'nodes'/name/'status.json').read_text())
        row.update(task_slots=status['occupied_slots'],completed=status['completed_tasks'],
            queue_age_seconds=time.time()-status['at'],active_jobs=len(status['active']))
    except Exception as error:
        row['error']=str(error)
    return row


def main():
    for key in list(os.environ):
        if key.lower() in ('http_proxy','https_proxy','all_proxy'):
            os.environ.pop(key)
    M.mkdir(exist_ok=True)
    started=time.time()
    samples=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        while True:
            rows=list(pool.map(sample,NODES))
            record=dict(at=time.time(),elapsed_seconds=time.time()-started,nodes=rows)
            samples.append(record)
            with (M/'samples.jsonl').open('a') as stream:
                stream.write(json.dumps(record)+'\n')
            (M/'latest.json').write_text(json.dumps(record,indent=2))
            print(json.dumps(dict(elapsed=round(record['elapsed_seconds']),nodes=[dict(node=r['node'],
                gpu=r.get('gpu_mean'),running=r.get('model_running'),slots=r.get('task_slots'),
                completed=r.get('completed'),error=r.get('error')) for r in rows])),flush=True)
            if time.time()-started>=600:
                break
            time.sleep(min(30,max(0,600-(time.time()-started))))
    summary=[]
    for name,_,_ in NODES:
        rows=[r for sample in samples for r in sample['nodes'] if r['node']==name]
        valid=[r for r in rows if 'error' not in r]
        summary.append(dict(node=name,samples=len(rows),valid_samples=len(valid),
            gpu_mean=statistics.mean(r['gpu_mean'] for r in valid) if valid else None,
            gpu_min=min((r['gpu_mean'] for r in valid),default=None),
            fraction_at_least80=sum(r['gpu_mean']>=80 for r in valid)/len(valid) if valid else None,
            completed_delta=valid[-1]['completed']-valid[0]['completed'] if valid else None,
            final=valid[-1] if valid else None))
    result=dict(started=started,finished=time.time(),duration_seconds=time.time()-started,nodes=summary)
    (M/'summary.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
