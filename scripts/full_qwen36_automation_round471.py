"""Wait for the replacement Qwen3.6 service, then run the selected main method."""
import fcntl,json,os,socket,subprocess,time
from pathlib import Path
import httpx
from scripts.queue_skills_tuning_round416 import read,write,environment
from scripts.search_automationbench_round468 import scores,PY,OFFICIAL,BENCH
ROOT=Path('/cpfs01/pnx/power_agent')
RUN=ROOT/'artifacts/qwen36_automation_round471_20261101'
def launch(job,pending,attempt):
    folder=Path(job['folder']);env=environment()
    from scripts.run_research_supplement_round326 import environment as gateway_environment
    env.update(gateway_environment(folder))
    endpoints=['http://109.22.128.141:8000']
    env.update(RESEARCH_GATEWAY_PORT=str(job['port']),QWEN36_PRIMARY_BACKEND=endpoints[0],
        QWEN36_BACKENDS=','.join(endpoints),SKILLSBENCH_BACKEND_ALLOWLIST=','.join(endpoints),
        SKILLSBENCH_REQUIRE_READY_PRIMARY='0',SKILLSBENCH_CONCURRENCY_PER_ARM='4',
        SKILLSBENCH_CONCURRENCY_PER_BACKEND='4',AUTOMATION_ELASTIC_POOL_ROUND441='0')
    with (folder/'gateway.log').open('a') as log:
        gateway=subprocess.Popen([str(PY),'-u',str(ROOT/'scripts/automationbench_gateway_round471.py')],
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
                '--model','Qwen/Qwen3.6-35B-A3B','--base-url',f'http://127.0.0.1:{job["port"]}/thought05/automationbench/v1',
                '--api-key','EMPTY','--toolset','api','--domains','all','--tasks',','.join(pending),
                '--max-steps','50','--max-concurrent','4','--save-every','1','--export-json',str(output)],
                cwd=ROOT,env=official,stdin=subprocess.DEVNULL,stdout=log,stderr=log)
        return gateway,child
    except BaseException:
        gateway.terminate();gateway.wait(timeout=30);raise

def ready():
    endpoint=read(RUN/'registration.json')['endpoint']
    with httpx.Client(trust_env=False,timeout=4) as client:
        try:
            info=client.get(endpoint+'/get_model_info');info.raise_for_status();data=info.json()
            if data.get('model_path')!='/cpfs01/pnx/models/Qwen/Qwen3.6-35B-A3B':return False
            client.get(endpoint+'/health').raise_for_status()
        except httpx.HTTPError:return False
    with httpx.Client(trust_env=False,timeout=120) as client:
        response=client.post(endpoint+'/generate',json=dict(text='<|im_start|>user\nReply OK.<|im_end|>\n<|im_start|>assistant\n',sampling_params=dict(max_new_tokens=8,temperature=0)))
        response.raise_for_status()
        write(RUN/'readiness.json',dict(at=time.time(),endpoint=endpoint,model=data,smoke_status=response.status_code,smoke_output=response.json().get('text'),passed=True))
    return True

def report(reg):
    selected={}
    for j in reg['jobs']:
        for task,value in scores(j).items():selected.setdefault(task,value)
    result=dict(at=time.time(),model=reg['model'],candidate=reg['candidate'],completed=len(selected),planned=600,passed=sum(v['passed'] for v in selected.values()),mean_reward=sum(v['score'] for v in selected.values())/len(selected) if selected else None,complete=len(selected)==600,baseline_comparison='No Qwen3.6 base rerun or cross-model baseline comparison authorized in this campaign.')
    write(RUN/'summary.json',result)
    write(RUN/'selected_results.json',dict(result,tasks=[dict(name=t,**selected[t]) for t in reg['canonical_tasks'] if t in selected]))
    return selected

def main():
    reg=read(RUN/'registration.json');active={};attempts={};errors={}
    with (RUN/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while not ready():
            write(RUN/'status.json',dict(at=time.time(),phase='waiting_for_qwen36_service',endpoint=reg['endpoint'],new_job=read(RUN/'replacement.json')['new_job'],active={},errors=errors))
            time.sleep(15)
        while True:
            for name,(g,c,j) in list(active.items()):
                if c.poll() is not None:
                    g.terminate();g.wait(timeout=30)
                    if c.returncode:errors[name]=dict(code=c.returncode,at=time.time())
                    del active[name]
            selected=report(reg)
            for j in reg['jobs']:
                if j['id'] in active or attempts.get(j['id'],0)>=3:continue
                pending=[t for t in j['tasks'] if t not in selected]
                if not pending or time.time()>reg['admission_deadline']:continue
                attempts[j['id']]=attempts.get(j['id'],0)+1
                try:
                    g,c=launch(j,pending,attempts[j['id']]);active[j['id']]=(g,c,j)
                except Exception as exc:errors[j['id']]=dict(error=str(exc),at=time.time())
                write(RUN/'status.json',dict(at=time.time(),phase='running',active={n:dict(gateway=g.pid,evaluation=c.pid) for n,(g,c,_) in active.items()},attempts=attempts,errors=errors,physical_cap=6))
            if not active:break
            time.sleep(15)
if __name__=='__main__':main()
