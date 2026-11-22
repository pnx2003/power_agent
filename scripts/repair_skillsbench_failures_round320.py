"""Retry missing outcomes after fixing package downloads and model context budgets."""
import json
import os
from pathlib import Path
import signal
import subprocess
import time

ROOT=Path('/cpfs01/pnx/power_agent')
D=Path(os.environ.get('SKILLSBENCH_RUN_DIR',str(ROOT/'artifacts/skillsbench_official_round312_20261019')))
TAG=os.environ.get('SKILLSBENCH_RETRY_TAG','round320')
PILOTS={('base','data-to-d3'),('thought05','court-form-filling')}

def write(name,value):
    path=D/name;temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');temporary.replace(path)

def main():
    state=json.loads((D/'retry_controller_round315.json').read_text())
    old=state['pid']
    try:os.kill(old,signal.SIGTERM);os.kill(old,signal.SIGCONT)
    except ProcessLookupError:pass
    for _ in range(100):
        proc=Path(f'/proc/{old}/stat')
        if not proc.exists() or proc.read_text().split()[2]=='Z':break
        time.sleep(.1)
    else:raise RuntimeError('Previous controller did not exit')
    manifest=json.loads((D/'manifest.json').read_text())
    valid=[r for r in manifest['rows'] if r.get('valid')]
    write('preserved_valid_round320.json',valid)
    retried=[]
    for row in manifest['rows']:
        if row.get('valid') or row['phase'] in {'running','resource_blocked'}:continue
        retried.append(dict(arm=row['arm'],task=row['task'],previous_error=str(row.get('error'))[:400]))
        row.update(phase='queued',valid=False,reward=None,retry_round=TAG,
                   attempt_limit=len(row.get('attempts',[]))+1)
    write('manifest.json',manifest)
    (D/'admission_finished_retry_round315.json').unlink(missing_ok=True)
    write('repair_round320.json',dict(at=time.time(),phase='pilot',preserved_valid=len(valid),
        retry_count=len(retried),retried=retried,unchanged_resource_blocked=12,
        policy='Original tasks, skills, scores, sampling and resource limits; explicit prerequisite/transport repairs only'))
    env=dict(os.environ,SKILLSBENCH_VM_WORKERS_PER_ARM=os.environ.get('SKILLSBENCH_VM_WORKERS_PER_ARM','12'),SKILLSBENCH_RETRY_TAG=TAG,
        SKILLSBENCH_DOWNLOAD_PROXY_PORT=os.environ.get('SKILLSBENCH_DOWNLOAD_PROXY_PORT','18842'),SKILLSBENCH_RELIABLE_DOWNLOADS='1',
        SKILLSBENCH_KEEP_RETRY_VMS='1',SKILLSBENCH_TASK_ARCHIVE=str(D/'tasks_repair_round320.tar.gz'),
        SKILLSBENCH_AGENT_RUNTIME_CACHE=str(D/'official_agent_runtime_round320.tar.gz'),
        SKILLSBENCH_NEW_WORKER_GATEWAY=os.environ.get('SKILLSBENCH_NEW_WORKER_GATEWAY','http://127.0.0.1:18812'))
    offset=(D/'physical_calls.jsonl').stat().st_size
    with (D/'retry_controller_round320.log').open('a') as log:
        child=subprocess.Popen(['/cpfs01/pnx/miniconda3/envs/tb2.1/bin/python','-u',
            str(ROOT/'scripts/run_skillsbench_retry_round315.py')],cwd=ROOT,env=env,
            stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    write('repair_controller_launch_round320.json',dict(pid=child.pid,monitor_pid=os.getpid(),at=time.time()))
    try:os.kill(1956992,signal.SIGCONT)
    except ProcessLookupError:pass
    if TAG!='round320' or (D/'repair_pilot_verified_round320.json').exists():return
    counts=dict.fromkeys(PILOTS,0)
    while child.poll() is None:
        with (D/'physical_calls.jsonl').open() as stream:
            stream.seek(offset)
            while True:
                start=stream.tell();line=stream.readline()
                if not line or not line.endswith('\n'):stream.seek(start);break
                call=json.loads(line);key=(call['arm'],call.get('scenario'))
                if key in counts and call.get('status')==200:counts[key]+=1
            offset=stream.tell()
        if all(n>=2 for n in counts.values()):
            write('repair_pilot_verified_round320.json',dict(at=time.time(),
                successful_model_round_trips={':'.join(k):v for k,v in counts.items()},
                download_proxy_port=18841,policy='Both official pilot agents reached repeated model inference after environment construction'))
            print('Both official pilots passed environment setup and repeated model inference; bulk released',flush=True)
            return
        current=json.loads((D/'manifest.json').read_text())['rows']
        failed=[dict(arm=r['arm'],task=r['task'],error=str(r.get('error'))[-1500:]) for r in current
                if (r['arm'],r['task']) in PILOTS and r['phase'] in {'terminal','infrastructure_error'} and not r.get('valid')]
        if failed:
            write('repair_pilot_failed_round320.json',dict(at=time.time(),failed=failed))
            raise RuntimeError('Pilot failed; keep bulk admission closed and inspect repair_pilot_failed_round320.json')
        time.sleep(10)
    raise RuntimeError('Retry controller exited before pilot verification')

if __name__=='__main__':main()
