"""Run the registered corrected Base now on an exclusively reserved replica."""
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import httpx

ROOT=Path('/cpfs01/pnx/power_agent')
sys.path.insert(0,str(ROOT))
from scripts import run_research_supplement_round326 as campaign

D=campaign.D
BACKEND='http://109.22.128.149:18600'
ORIGINAL=campaign.ASSETS/'backend_readiness_149.json'
PRIVATE=D/'backend_readiness_priority149_round327.json'
PARTITION=D/'priority_base_partition_round327.json'


def watcher_pid():
    for path in Path('/proc').glob('[0-9]*/cmdline'):
        try:
            argv=path.read_bytes().split(b'\0')
        except FileNotFoundError:
            continue
        if (any(a.endswith(b'/watch_skillsbench_139_model_round310.py') for a in argv)
                and str(ORIGINAL).encode() in argv):
            return int(path.parent.name)
    raise RuntimeError('The original .149 readiness watcher was not found')


def reserve():
    pid=watcher_pid()
    original=json.loads(ORIGINAL.read_text())
    if original.get('phase')!='ready' or original.get('backend')!=BACKEND:
        raise RuntimeError('The reserved model replica is not ready')
    record=dict(at=campaign.now(),phase='reserving',watcher_pid=pid,backend=BACKEND,
                original_readiness=str(ORIGINAL),private_readiness=str(PRIVATE),
                previous_state=original,per_backend_concurrency=8,
                allocation='Current method keeps local replica; first registered Base uses .149 exclusively.')
    campaign.write(PARTITION,record)
    os.kill(pid,signal.SIGSTOP)
    campaign.write(ORIGINAL,dict(phase='reserved_for_priority_base_round327',host='109.22.128.149',
        checked_at_epoch=time.time(),backend=BACKEND))
    # Wait until the existing gateway has removed this replica and drained it.
    for _ in range(1200):
        try:
            health=httpx.get('http://127.0.0.1:18726/health',trust_env=False,timeout=3).json()
            drained=BACKEND not in health['backends'] and health['backend_active'].get(BACKEND,0)==0
        except httpx.ConnectError:
            drained=True
        if drained:break
        time.sleep(1)
    else:
        raise RuntimeError('Existing requests on the reserved replica did not drain')
    campaign.write(PRIVATE,dict(phase='validating',host='109.22.128.149',checked_at_epoch=time.time()))
    with (D/'priority_base_watcher_round327.log').open('a') as log:
        watcher=subprocess.Popen([str(campaign.PYTHON),'-u',str(ROOT/'scripts/watch_skillsbench_139_model_round310.py'),
            '--host','109.22.128.149','--state-file',str(PRIVATE)],cwd=ROOT,
            stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    record.update(phase='reserved',private_watcher_pid=watcher.pid,drained_at=campaign.now())
    campaign.write(PARTITION,record)
    return record


def release():
    if not PARTITION.exists():return
    record=json.loads(PARTITION.read_text())
    if record['phase']=='released':return
    pid=record.get('private_watcher_pid')
    if pid and Path(f'/proc/{pid}').exists():os.kill(pid,signal.SIGTERM)
    state=json.loads(PRIVATE.read_text()) if PRIVATE.exists() else record['previous_state']
    campaign.write(ORIGINAL,state)
    if Path(f"/proc/{record['watcher_pid']}").exists():os.kill(record['watcher_pid'],signal.SIGCONT)
    campaign.write(PRIVATE,dict(phase='released',checked_at_epoch=time.time(),backend=BACKEND))
    record.update(phase='released',released_at=campaign.now())
    campaign.write(PARTITION,record)


def pool_preflight(folder):
    tools=[dict(type='function',function=dict(name='Read',description='Read a file.',
        parameters=dict(type='object',properties=dict(file_path=dict(type='string')),required=['file_path'])))]
    body=dict(model='Qwen/Qwen3.5-35B-A3B',max_tokens=2048,tools=tools,
        messages=[dict(role='user',content='Use Read to read /workspace/pool-check.txt. Make the tool call now.')])
    url=f'http://127.0.0.1:{campaign.PORT}/thought05/pool/v1/chat/completions'
    with httpx.Client(trust_env=False,timeout=180) as client:
        r=client.post(url,json=body);r.raise_for_status()
        message=r.json()['choices'][0]['message']
        if not message.get('reasoning_content') or not message.get('tool_calls'):
            raise RuntimeError('Worker preflight did not produce native reasoning and a tool call')
        message.pop('reasoning_content')
        body['messages'].append(message)
        body['messages'].extend(dict(role='tool',tool_call_id=c['id'],content='pool-check data') for c in message['tool_calls'])
        r=client.post(url,json=body);r.raise_for_status()
    records=[json.loads(l) for l in (folder/'clawarena_history_normalization.jsonl').read_text().splitlines()]
    if records[-1]['role']!='pool' or records[-1]['restored_assistant_turns']!=1:
        raise RuntimeError('Worker reasoning history was not restored')
    main_records=[json.loads(l) for l in (folder/'preflight/clawarena_history_normalization.jsonl').read_text().splitlines()]
    if not any(r['role']=='main' and r['restored_assistant_turns']==1 for r in main_records):
        raise RuntimeError('Base manager reasoning history was not restored')
    stages=[json.loads(l) for l in (folder/'preflight/sampling_stages.jsonl').read_text().splitlines()]
    if any(r['recovery'] or any(s['parameters']!=dict(temperature=.6,top_p=.95,top_k=20,presence_penalty=0.) for s in r['stages']) for r in stages):
        raise RuntimeError('Base must retain its original fixed sampling policy')
    for name in ['physical_calls.jsonl','sampling_stages.jsonl','research_replies.jsonl',
                 'clawarena_history_normalization.jsonl','clawarena_reasoning_history.jsonl']:
        path=folder/name
        if path.exists():
            target=folder/'preflight'/name
            with target.open('a') as out:out.write(path.read_text())
            path.unlink()
    campaign.write(folder/'preflight/history_repair_round327.json',dict(at=campaign.now(),passed=True,
        manager_restored=True,worker_restored=True,fixed_base_parameters_verified=True))


def main():
    lock=(D/'campaign.lock').open('w')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    plan=campaign.prepare()
    job=plan['jobs'][0]
    assert job['benchmark']=='clawarena' and job['policy']=='fixed_base'
    folder=D/'jobs'/job['id']
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/'terminal.json').exists():raise RuntimeError('Preserve the completed first Base job')
    campaign.write(folder/'job.json',job)
    shutil.copyfile(D/'inventory.json',folder/'inventory.json')
    status=dict(at=campaign.now(),pid=os.getpid(),phase='reserving_priority_base',
        job=job['id'],policy=job['policy'],benchmark='clawarena',completed_jobs=0,
        planned_jobs=len(plan['jobs']),completed_units=0,planned_units=len(job['tasks']),
        per_backend_concurrency=8,method_continues=True)
    campaign.write(D/'progress.json',status)
    campaign.write(ROOT/'artifacts/clawarena_base_current_run.json',dict(status,directory=str(folder)))
    campaign.write(ROOT/'artifacts/research_supplement_current_run.json',dict(status,directory=str(D)))
    gateway=None
    started=time.monotonic()
    try:
        partition=reserve()
        campaign.write(folder/'execution.json',dict(started_at=campaign.now(),controller_pid=os.getpid(),
            adapter_revision='clawarena-round324',priority_allocation=partition,
            source='First predeclared Base job moved forward; no extra benchmark replication.'))
        env=campaign.environment(folder)
        env['SKILLSBENCH_BACKEND_ALLOWLIST']=BACKEND
        env['SKILLSBENCH_READINESS_FILES']=str(PRIVATE)
        gateway=campaign.gateway_start(folder,env)
        status.update(phase='preflight',gateway_pid=gateway.pid)
        campaign.write(D/'progress.json',status)
        campaign.preflight(folder,job)
        pool_preflight(folder)
        status.update(at=campaign.now(),phase='running',started_at=campaign.now())
        campaign.write(D/'progress.json',status)
        result=campaign.claw_job(folder,job,env,status)
        campaign.write(folder/'terminal.json',dict(at=campaign.now(),wall_seconds=time.monotonic()-started,**result))
    except Exception as exc:
        status.update(at=campaign.now(),phase='needs_attention',error=repr(exc))
        campaign.write(D/'progress.json',status)
        # No terminal benchmark result: failed setup must not look like a completed Base.
        campaign.write(folder/'priority_error_round327.json',status)
        raise
    finally:
        if gateway:
            gateway.terminate();gateway.wait(timeout=30)
        release()
    subprocess.run([str(campaign.PYTHON),str(ROOT/'scripts/summarize_research_supplement_round326.py')],cwd=ROOT,check=True)
    fcntl.flock(lock,fcntl.LOCK_UN)
    with (D/'controller.log').open('a') as log:
        child=subprocess.Popen([str(campaign.PYTHON),'-u',str(ROOT/'scripts/run_research_supplement_round326.py')],cwd=ROOT,
            stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    campaign.write(D/'priority_base_handoff_round327.json',dict(at=campaign.now(),next_controller_pid=child.pid,
        completed_job=job['id'],remaining_jobs=len(plan['jobs'])-1))


if __name__=='__main__':main()
