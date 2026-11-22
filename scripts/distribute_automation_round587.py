"""Shard only the remaining fixed-seed tasks; merge first valid outcomes."""
import json
import os
from pathlib import Path
import signal
import subprocess
import time
import urllib.request

R = Path('/cpfs01/pnx/power_agent')
M = R/'artifacts/qwen35_latest_transfer_round578_20261112'
F = M/'automation_thought_diversity/remaining'
D = R/'artifacts/automation_distributed_round587_20261113'
PY = R/'artifacts/clawarena_team_env_round305/bin/python'


def read(p):
    return json.loads(p.read_text()) if p.exists() else {}


def write(p,value):
    t=p.with_name(p.name+f'.tmp587-{os.getpid()}')
    t.write_text(json.dumps(value,indent=2))
    t.replace(p)


def alive(pid):
    try:
        return Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[0]!='Z'
    except (FileNotFoundError,ProcessLookupError):
        return False


def main():
    from scripts.assess_automation_tuning_round493 import outcomes
    D.mkdir(exist_ok=True)
    env={k:v for k,v in os.environ.items() if k.lower() not in ('http_proxy','https_proxy','all_proxy')}
    env.update(PYTHONPATH=str(R),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',AGENTBAY_LOG_LEVEL='CRITICAL')
    registration=read(D/'registration.json')
    if not registration:
        # Install the handoff before stopping the evaluator. Its existing
        # parent will adopt a result-waiter instead of launching duplicate work.
        write(F/'automation_delegation_round587.json',dict(at=time.time(),controller=str(D)))
        state=read(F/'supervisor.json')
        if alive(state.get('supervisor_pid',0)):
            assert str(F/'supervisor.json').encode() in Path(f"/proc/{state['supervisor_pid']}/cmdline").read_bytes()
            os.kill(state['supervisor_pid'],signal.SIGTERM)
            while alive(state['supervisor_pid']):
                time.sleep(.2)
        # This model serves the stopped Automation evaluator; remove its
        # disconnected native requests before assigning the local shard.
        pool=read(R/'artifacts/qwen35_role_pool_round585_20261113/status.json')
        if pool.get('nodes',{}).get('http://127.0.0.1:18612',{}).get('active',0)==0:
            opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
            request=urllib.request.Request('http://127.0.0.1:18612/abort_request',
                data=json.dumps(dict(rid='',abort_all=True)).encode(),headers={'Content-Type':'application/json'})
            with opener.open(request,timeout=10) as response:
                response.read()
        base=read(F/'job.json')
        retained=outcomes(F)
        pending=[t for t in base['tasks'] if t not in retained]
        jobs=[]
        for index in range(6):
            folder=D/f'shard{index}';folder.mkdir(exist_ok=True)
            endpoint='http://109.22.117.207:18610' if index==0 else 'http://127.0.0.1:18618'
            job=dict(base,id=f'qwen35_automation_distributed587_{index}',folder=str(folder),
                tasks=pending[index::6],port=48020+index,concurrency=12,
                endpoint=endpoint,endpoints=[endpoint],endpoint_caps538={endpoint:12},
                slot_directory=str(M/'request_slots' if index==0 else folder/'request_slots'))
            job.pop('automation_delegation_round587',None)
            Path(job['slot_directory']).mkdir(exist_ok=True)
            write(folder/'job.json',job)
            jobs.append(dict(id=f'shard{index}',folder=str(folder),spec=str(folder/'job.json'),planned=len(job['tasks']),local=index==0))
        registration=dict(at=time.time(),preserved=len(retained),remaining=len(pending),workers_per_shard=12,
            jobs=jobs,policy='Same seed111, full original task index, tools, prompts, token and step budgets. Disjoint missing tasks; first valid result, including zero.')
        write(D/'registration.json',registration)
    children={};starts={}
    target=F/'attempt587.completed.jsonl'
    while True:
        for key,child in list(children.items()):
            if child.poll() is not None:
                child.wait();del children[key]
        selected=outcomes(F)
        rows=[]
        for item in registration['jobs']:
            folder=Path(item['folder'])
            # Copy original complete records, retaining their original source.
            for p in sorted(folder.glob('attempt*.completed.jsonl')):
                for line in p.open():
                    if not line.endswith('\n'):continue
                    x=json.loads(line);info=x.get('info')or{}
                    if isinstance(info,str):info=json.loads(info)
                    name=info.get('task_name')
                    if not name or name in selected or x.get('error') or (x.get('_debug')or{}).get('errors'):continue
                    x['_continuation_source587']=str(p)
                    with target.open('a') as stream:
                        stream.write(json.dumps(x,ensure_ascii=False)+'\n');stream.flush()
                    selected[name]=dict(score=float(x['reward']))
            n=len(outcomes(folder))
            if n<item['planned'] and item['id'] not in children and starts.get(item['id'],0)<3:
                with (folder/'dispatch.log').open('ab') as log:
                    children[item['id']]=subprocess.Popen([str(PY),str(R/'scripts/process_supervisor_round457.py'),
                        '--state',str(folder/'supervisor.json'),'--',str(PY),
                        str(R/'scripts/run_experiment_job_round509.py'),'--job',item['spec']],
                        cwd=R,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log)
                starts[item['id']]=starts.get(item['id'],0)+1
            rows.append(dict(id=item['id'],completed=n,planned=item['planned'],running=item['id'] in children,starts=starts.get(item['id'],0)))
        write(D/'status.json',dict(at=time.time(),completed=len(selected),planned=600,workers=72,shards=rows))
        if len(selected)==600:
            break
        if not children and all(starts.get(x['id'],0)>=3 or len(outcomes(Path(x['folder'])))>=x['planned'] for x in registration['jobs']):
            write(D/'needs_attention.json',dict(at=time.time(),completed=len(selected),planned=600));break
        time.sleep(10)
    for child in children.values():
        child.wait()


if __name__=='__main__':
    main()
