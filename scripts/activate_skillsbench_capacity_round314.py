"""Drain model transport, preserve history, then adopt trials with 24 workers."""
import concurrent.futures
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import httpx

ROOT=Path('/cpfs01/pnx/power_agent')
D=ROOT/'artifacts/skillsbench_official_round312_20261019'
os.environ['SKILLSBENCH_RUN_DIR']=str(D)
sys.path.insert(0,str(ROOT))
from scripts import run_skillsbench_official_round310 as base
from scripts.snapshot_skillsbench_gateway_history_round313 import snapshot

PYTHON=ROOT/'artifacts/clawarena_team_env_round305/bin/python'
FLAG='/tmp/skillsbench-capacity-drain-round314'
PAUSE='''#!/bin/bash
while test -f FLAG; do
 for cid in $(sudo docker ps --filter status=running -q); do sudo docker pause "$cid" >/dev/null 2>&1; done
 sleep .5
done
'''.replace('FLAG',FLAG)

def pause(record):
    session=base.AgentBay().get(record['session_id']).session
    session.file_system.write_file(FLAG+'.sh',PAUSE)
    base.command(session,f'touch {FLAG}; nohup bash {FLAG}.sh >{FLAG}.log 2>&1 < /dev/null & echo $!')
    return session

def resume(session):
    base.command(session,f'rm -f {FLAG}; sudo docker ps --filter status=paused -q | xargs -r sudo docker unpause >/dev/null',timeout=30)

def main():
    old_controller=json.loads((D/'controller_launch.json').read_text())['pid']
    records=json.loads((D/'reused_sessions.json').read_text())
    records=[r for r in records if r.get('success') and int(r['worker'].rsplit('-',1)[1])<4]
    sessions=[]
    os.kill(old_controller,signal.SIGSTOP)
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            sessions=list(pool.map(pause,records))
        time.sleep(2)
        with httpx.Client(trust_env=False,timeout=3) as client:
            for _ in range(120):
                health=client.get('http://127.0.0.1:18810/health').json()
                if not any(health['active'].values()):break
                time.sleep(1)
            else:raise RuntimeError('Gateway still active after drain; keep old gateway')
        time.sleep(2)
        snapshot()
        os.kill(966324,signal.SIGTERM)
        env=dict(os.environ,SKILLSBENCH_CONCURRENCY_PER_ARM='12',SKILLSBENCH_CONCURRENCY_PER_BACKEND='8',
                 SKILLSBENCH_READINESS_FILES=str(D/'backend_readiness.json')+','+str(D/'backend_readiness_149.json'))
        time.sleep(1)
        gateway=subprocess.Popen([str(PYTHON),'-u',str(ROOT/'scripts/skillsbench_official_gateway_round310.py')],
            cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=(D/'gateway_capacity_round314.log').open('a'),stderr=subprocess.STDOUT,start_new_session=True)
        with httpx.Client(trust_env=False,timeout=2) as client:
            for _ in range(120):
                if gateway.poll() is not None:raise RuntimeError('New gateway failed; inspect gateway_capacity_round314.log')
                try:
                    health=client.get('http://127.0.0.1:18810/health').json()
                    if health.get('cap_per_backend')==8 and len(health['backends'])==3:break
                except httpx.TransportError:pass
                time.sleep(.5)
            else:raise RuntimeError('New three-backend gateway startup failed')
        os.kill(old_controller,signal.SIGTERM);os.kill(old_controller,signal.SIGCONT)
        base.save('capacity_activation_round314.json',dict(at=base.now(),phase='gateway_ready',gateway_pid=gateway.pid,health=health))
    finally:
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(resume,sessions))
    controller=subprocess.Popen([base.PYTHON,'-u',str(ROOT/'scripts/run_skillsbench_corrected_round312.py')],cwd=ROOT,env=env,
        stdin=subprocess.DEVNULL,stdout=(D/'controller_capacity_round314.log').open('a'),stderr=subprocess.STDOUT,start_new_session=True)
    base.save('capacity_activation_round314.json',dict(at=base.now(),phase='active',gateway_pid=gateway.pid,
        controller_pid=controller.pid,workers=24,cap_per_arm=12,cap_per_backend=8,backends=health['backends'],history_call_ids=health['cached_assistant_turns']))
    print(json.dumps(dict(phase='active',gateway_pid=gateway.pid,controller_pid=controller.pid)),flush=True)

if __name__=='__main__':main()
