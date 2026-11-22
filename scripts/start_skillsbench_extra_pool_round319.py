"""Keep current inference running and route new sandbox workers to the three added servers."""
import json
import os
from pathlib import Path
import signal
import subprocess
import time

import httpx

ROOT=Path('/cpfs01/pnx/power_agent')
D=ROOT/'artifacts/skillsbench_official_round312_20261019'
PYTHON=ROOT/'artifacts/clawarena_team_env_round305/bin/python'
ADDED=[f'http://109.22.128.{suffix}:18600' for suffix in ('162','139','159')]

def main():
    env=dict(os.environ,SKILLSBENCH_RUN_DIR=str(D),SKILLSBENCH_GATEWAY_PORT='18812',
        SKILLSBENCH_CONCURRENCY_PER_ARM='24',SKILLSBENCH_CONCURRENCY_PER_BACKEND='8',
        SKILLSBENCH_BACKEND_ALLOWLIST=','.join(ADDED),
        SKILLSBENCH_READINESS_FILES=str(D/'backend_readiness.json')+','+str(D/'backend_readiness_149.json'))
    gateway=subprocess.Popen([str(PYTHON),'-u',str(ROOT/'scripts/skillsbench_official_gateway_round310.py')],cwd=ROOT,env=env,
        stdin=subprocess.DEVNULL,stdout=(D/'gateway_added_pool_round319.log').open('a'),stderr=subprocess.STDOUT,start_new_session=True)
    with httpx.Client(trust_env=False,timeout=3) as client:
        for _ in range(120):
            if gateway.poll() is not None:raise RuntimeError('Additional gateway exited; inspect gateway_added_pool_round319.log')
            try:
                health=client.get('http://127.0.0.1:18812/health').json()
                if set(health['backends'])==set(ADDED):break
            except httpx.TransportError:pass
            time.sleep(.5)
        else:raise RuntimeError('Three added backends did not become ready')
        for _ in range(3):
            response=client.post('http://127.0.0.1:18812/base/__backend_probe_round319__/v1/chat/completions',
                json=dict(model='Qwen/Qwen3.5-35B-A3B',messages=[dict(role='user',content='Reply OK.')],max_completion_tokens=4),timeout=60)
            response.raise_for_status()
    state=json.loads((D/'retry_controller_round315.json').read_text())
    old=state['pid'];os.kill(old,signal.SIGTERM)
    for _ in range(30):
        proc=Path(f'/proc/{old}/stat')
        if not proc.exists() or proc.read_text().split()[2]=='Z':break
        time.sleep(.1)
    else:raise RuntimeError('Previous controller did not stop')
    controller_env=dict(os.environ,SKILLSBENCH_VM_WORKERS_PER_ARM='20',SKILLSBENCH_RETRY_TAG='round318',
        SKILLSBENCH_NEW_WORKER_GATEWAY='http://127.0.0.1:18812')
    controller=subprocess.Popen(['/cpfs01/pnx/miniconda3/envs/tb2.1/bin/python','-u',str(ROOT/'scripts/run_skillsbench_retry_round315.py')],
        cwd=ROOT,env=controller_env,stdin=subprocess.DEVNULL,stdout=(D/'retry_controller_capacity_round319.log').open('a'),stderr=subprocess.STDOUT,start_new_session=True)
    record=dict(at=time.time(),phase='active',mode='Disjoint backend pools; existing tasks continue on legacy gateway; newly prepared workers use added pool',
        legacy_gateway_pid=1080359,legacy_gateway_port=18810,added_gateway_pid=gateway.pid,added_gateway_port=18812,
        controller_pid=controller.pid,added_backends=ADDED,cap_per_backend=8,model_capacity_when_all_five_ready=40,
        maximum_vm_workers_per_arm=20)
    (D/'capacity_activation_round319.json').write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(record),flush=True)

if __name__=='__main__':main()
