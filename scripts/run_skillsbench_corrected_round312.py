"""Run corrected paired SkillsBench trials on the eight already prepared VMs."""
import concurrent.futures
import json
import os
from pathlib import Path
import subprocess
import time
import signal

ROOT=Path('/cpfs01/pnx/power_agent')
D=Path(os.environ.get('SKILLSBENCH_RUN_DIR',str(ROOT/'artifacts/skillsbench_official_round312_20261019')))
os.environ['SKILLSBENCH_RUN_DIR']=str(D)
os.environ['SKILLSBENCH_RUN_TAG']='round312'
import sys
sys.path.insert(0,str(ROOT))
from power_agent.skillsbench_attempt_state_round320 import retire_lost_attempt
from scripts import run_skillsbench_official_round310 as base
from scripts.background_processes_round457 import track

INITIAL={'base-0':'drone-planning-control','base-1':'civ6-adjacency-optimizer',
         'base-2':'dialogue-parser','base-3':'3d-scan-calc',
         'thought05-0':'dialogue-parser','thought05-1':'civ6-adjacency-optimizer',
         'thought05-2':'3d-scan-calc','thought05-3':'drone-planning-control'}

PREPARE='''#!/bin/bash
while true; do
 for cid in $(sudo docker ps -q); do
  if sudo docker exec "$cid" test -f /tmp/benchflow-verifier-runtime-round312; then continue; fi
  sudo docker cp /tmp/skillsbench-official/verifier-tools.tar.gz "$cid":/tmp/benchflow-verifier-tools.tar.gz
  sudo docker exec "$cid" tar -xzf /tmp/benchflow-verifier-tools.tar.gz -C /
 done
 sleep 3
done
'''


def worker(record,session=None):
    identifier=record['worker'];arm=identifier.rsplit('-',1)[0]
    if session is None:session=base.AgentBay().get(record['session_id']).session
    if session is None:raise RuntimeError('Prepared SkillsBench session expired; reprovision this worker')
    with base.LOCK:
        base.workers[identifier]=dict(phase='ready',session_id=session.session_id)
        base.update()
    base.upload(session,D/'runtime/verifier-tools.tar.gz','/tmp/skillsbench-official/verifier-tools.tar.gz')
    session.file_system.write_file('/tmp/skillsbench-official/prepare-verifier-round312.sh',PREPARE)
    preparer=base.command(session,'nohup bash /tmp/skillsbench-official/prepare-verifier-round312.sh >/tmp/skillsbench-official/prepare-verifier-round312.log 2>&1 < /dev/null & echo $!').strip()
    log=(D/'relay-workers.log').open('a')
    config=D/'private'/f'{identifier}.json'
    relay_pids=[]
    for path in Path('/proc').glob('[0-9]*/cmdline'):
        try:
            argv=path.read_bytes().split(bytes([0]))
            if str(config).encode() in argv and any(a.endswith(b'/skillsbench_relay_worker_round310.py') for a in argv):relay_pids.append(int(path.parent.name))
        except (FileNotFoundError,ProcessLookupError,PermissionError):pass
    relays=[] if relay_pids else [subprocess.Popen([base.RELAY_PYTHON,str(ROOT/'scripts/skillsbench_relay_worker_round310.py'),
                             '--config',str(config),'--audit-dir',str(D/'transport'/identifier)],
              cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True) for _ in range(2)]
    relay_pids.extend(child.pid for child in relays)
    for child in relays:
        track(child)
    first=True
    try:
        while True:
            with base.LOCK:
                rows=[r for r in base.manifest['rows'] if r['arm']==arm and r['phase']=='queued'
                      and r['cpus']<=record.get('cpus',4) and r['memory_mb']<=record.get('memory_mb',7168)]
                active=next((r for r in base.manifest['rows'] if r.get('worker')==identifier and r['phase']=='running'),None)
                if active is None and (D/'stop_new_tasks_round433.json').exists():break
                from power_agent.experiment_priority_round376 import defer
                job_path=D/'job.json'
                job=json.loads(job_path.read_text()) if job_path.exists() else {}
                if active is None and defer(job.get('policy'),job.get('seed',111)):break
                retry=next((r for r in rows if r.get('retry_verifier_setup')),None)
                preferred=next((r for r in rows if first and r['task']==record.get('initial_task')),None)
                row=active or preferred or retry or next((r for r in rows if first and r['task']==INITIAL.get(identifier)),rows[0] if rows else None)
                first=False
                if row is None:break
                row.update(phase='running',worker=identifier,started_at=base.now())
                base.workers[identifier].update(phase='running',task=row['task'])
                base.update()
            with base.LOCK:
                if retire_lost_attempt(row,D,session.session_id):base.update()
            previous=row.get('attempts',[])
            if previous and previous[-1]['valid']:outcome=previous[-1]
            for attempt in range(len(previous)+1,row.get('attempt_limit',2)+1) if not previous or not previous[-1]['valid'] else []:
                from power_agent.skills_task_payload_round410 import prepare_task
                prepare_task(base,session,row)
                outcome=base.run_task(session,row,attempt)
                with base.LOCK:
                    row.setdefault('attempts',[]).append(outcome)
                    base.update()
                if outcome['valid']:break
            with base.LOCK:
                row.update(phase='terminal',finished_at=base.now(),**outcome)
                base.update()
            if os.environ.get('SKILLSBENCH_RETRY_TAG')=='round320' and row['task']==record.get('initial_task') and identifier in {'base-0','thought05-0'} and not outcome['valid']:
                break
            # This VM runs one trial at a time. Preserve images and build cache.
            base.command(session,'sudo docker ps -aq | xargs -r sudo docker rm -f >/dev/null',timeout=90)
        with base.LOCK:
            base.workers[identifier].update(phase='finished')
            base.update()
    except Exception as exc:
        with base.LOCK:
            base.workers[identifier].update(phase='infrastructure_error',error=str(exc)[:1500])
            for row in base.manifest['rows']:
                if row.get('worker')==identifier and row['phase']=='running':
                    row.update(phase='infrastructure_error',valid=False,error=str(exc)[:1500])
            base.update()
    finally:
        for pid in relay_pids:
            try:os.kill(pid,signal.SIGTERM)
            except ProcessLookupError:pass
        base.command(session,'kill '+preparer,timeout=15)
        log.close()


def main():
    sessions=json.loads((D/'reused_sessions.json').read_text())
    for path in sorted(D.glob('added_sessions_round*.json')):sessions.extend(json.loads(path.read_text()))
    sessions=list({r['worker']:r for r in sessions if r.get('success')}.values())
    for row in base.manifest['rows']:
        if row.get('valid') and row.get('test_pass_fraction') is None:
            error=base.verifier_setup_error(Path(row['attempt_directory'])/'artifacts')
            if error:
                row.update(phase='queued',valid=False,reward=None,error=error,retry_verifier_setup=True)
                row['attempts'][-1].update(valid=False,reward=None,error=error)
    base.save('controller_launch.json',dict(at=base.now(),pid=os.getpid(),
        policy=f'Corrected history adapter; official BenchFlow0.6.3/Claude Code; {base.CONCURRENCY_PER_ARM} VM workers per arm; preserve Docker images'))
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(sessions)) as pool:
        futures=[pool.submit(worker,r) for r in sessions if r.get('success')]
        for future in futures:future.result()
    with base.LOCK:base.update()
    base.save('admission_finished.json',dict(at=base.now()))


if __name__=='__main__':main()
