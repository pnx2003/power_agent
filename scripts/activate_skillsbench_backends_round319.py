"""Drain active trials briefly, load new backends, then adopt and expand workers."""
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
os.environ['SKILLSBENCH_RUN_DIR']=str(D);sys.path.insert(0,str(ROOT))
from scripts import run_skillsbench_official_round310 as base
PYTHON=ROOT/'artifacts/clawarena_team_env_round305/bin/python'
FLAG='/tmp/skillsbench-capacity-drain-round319'
SESSIONS={}
PAUSE=f"""#!/bin/bash
while test -f {FLAG}; do
 for cid in $(sudo docker ps --filter status=running -q); do sudo docker pause "$cid" >/dev/null 2>&1; done
 sleep .5
done
"""

def pause(record):
    session=base.AgentBay().get(record['session_id']).session
    SESSIONS[record['worker']]=session
    session.file_system.write_file(FLAG+'.sh',PAUSE)
    base.command(session,f'touch {FLAG}; nohup bash {FLAG}.sh >{FLAG}.log 2>&1 < /dev/null & echo $!')

def resume(session):
    base.command(session,f'rm -f {FLAG}; pkill -f "^bash {FLAG}.sh" 2>/dev/null || true; sudo docker ps --filter status=paused -q | xargs -r sudo docker unpause >/dev/null',timeout=30)

def main():
    state=json.loads((D/'retry_controller_round315.json').read_text())
    old_controller=state['pid'];replaced=False;gateway=None
    os.kill(old_controller,signal.SIGSTOP)
    try:
        manifest=json.loads((D/'manifest.json').read_text())
        owners={r['worker'] for r in manifest['rows'] if r['phase']=='running'}
        records=[dict(worker=name,session_id=state['workers'][name]['session_id']) for name in owners]
        with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:list(pool.map(pause,records))
        time.sleep(2)
        with httpx.Client(trust_env=False,timeout=3) as client:
            for _ in range(120):
                before=client.get('http://127.0.0.1:18810/health').json()
                if not any(before['active'].values()):break
                time.sleep(.5)
            else:raise RuntimeError('Gateway did not drain; preserve original service')
        time.sleep(1)
        os.kill(1080359,signal.SIGTERM)
        time.sleep(1)
        env=dict(os.environ,SKILLSBENCH_CONCURRENCY_PER_ARM='24',SKILLSBENCH_CONCURRENCY_PER_BACKEND='8',
            SKILLSBENCH_READINESS_FILES=str(D/'backend_readiness.json')+','+str(D/'backend_readiness_149.json'))
        gateway=subprocess.Popen([str(PYTHON),'-u',str(ROOT/'scripts/skillsbench_official_gateway_round310.py')],cwd=ROOT,env=env,
            stdin=subprocess.DEVNULL,stdout=(D/'gateway_capacity_round319.log').open('a'),stderr=subprocess.STDOUT,start_new_session=True)
        with httpx.Client(trust_env=False,timeout=2) as client:
            for _ in range(120):
                if gateway.poll() is not None:raise RuntimeError('New gateway exited; inspect gateway_capacity_round319.log')
                try:
                    health=client.get('http://127.0.0.1:18810/health').json()
                    if health.get('cap_per_arm')==24 and len(health['backends'])>=5:break
                except httpx.TransportError:pass
                time.sleep(.5)
            else:raise RuntimeError('Expanded gateway did not become ready')
        assert health['cached_assistant_turns']>=before['cached_assistant_turns'],(before,health)
        os.kill(old_controller,signal.SIGTERM);os.kill(old_controller,signal.SIGCONT);replaced=True
        base.save('capacity_activation_round319.json',dict(at=base.now(),phase='gateway_ready',gateway_pid=gateway.pid,
            health=health,previous_cached_call_ids=before['cached_assistant_turns']))
    finally:
        with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:list(pool.map(resume,list(SESSIONS.values())))
        if not replaced:
            try:os.kill(old_controller,signal.SIGCONT)
            except ProcessLookupError:pass
    env.update(SKILLSBENCH_VM_WORKERS_PER_ARM='20',SKILLSBENCH_RETRY_TAG='round318')
    controller=subprocess.Popen([base.PYTHON,'-u',str(ROOT/'scripts/run_skillsbench_retry_round315.py')],cwd=ROOT,env=env,
        stdin=subprocess.DEVNULL,stdout=(D/'retry_controller_capacity_round319.log').open('a'),stderr=subprocess.STDOUT,start_new_session=True)
    base.save('capacity_activation_round319.json',dict(at=base.now(),phase='active',gateway_pid=gateway.pid,controller_pid=controller.pid,
        maximum_vm_workers_per_arm=20,cap_per_backend=8,cap_per_arm=24,backends=health['backends'],
        preserved_assistant_call_ids=health['cached_assistant_turns']))
    print(json.dumps(dict(phase='active',gateway_pid=gateway.pid,controller_pid=controller.pid,backends=health['backends'])),flush=True)

if __name__=='__main__':main()
