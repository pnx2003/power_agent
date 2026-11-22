"""Wait for the official download, then launch an isolated local research critic."""
import json
import os
from pathlib import Path
import socket
import subprocess
import time
from datetime import datetime, timezone

ROOT = Path('/cpfs01/pnx/power_agent')
MODEL = Path('/cpfs01/models/bunny127/Agent-RRM')
MANIFEST = ROOT/'artifacts/local_agent_rrm_service_20261011.json'


def main():
    index = json.loads((MODEL/'model.safetensors.index.json').read_text())
    weights = sorted(set(index['weight_map'].values()))
    state = dict(at=datetime.now(timezone.utc).isoformat(), supervisor_pid=os.getpid(),
        status='waiting_for_download', model=str(MODEL), port=18700, gpu=0,
        remote_actor_services_changed=False, log=str(ROOT/'logs/local_agent_rrm_service_20261011.log'))
    MANIFEST.write_text(json.dumps(state, indent=2)+'\n')
    while not (ROOT/'artifacts/public_agent_rrm_download_20261011.json').exists():
        time.sleep(15)
    assert all((MODEL/name).exists() for name in weights)
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',18700))
    cmd = ['/usr/bin/python3','-m','sglang.launch_server','--model-path',str(MODEL),
        '--served-model-name','Agent-RRM','--host','127.0.0.1','--port','18700',
        '--tp-size','1','--mem-fraction-static','0.4','--context-length','32768',
        '--max-running-requests','4','--disable-cuda-graph']
    env = dict(os.environ,CUDA_VISIBLE_DEVICES='0')
    for key in ['http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','all_proxy']:
        env.pop(key,None)
    with open(state['log'],'a') as log:
        child = subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    state.update(at=datetime.now(timezone.utc).isoformat(),status='starting',server_pid=child.pid,command=cmd)
    MANIFEST.write_text(json.dumps(state,indent=2)+'\n')
    import requests
    session=requests.Session();session.trust_env=False
    while child.poll() is None:
        try:
            r=session.get('http://127.0.0.1:18700/health',timeout=3)
            if r.status_code==200:
                state.update(at=datetime.now(timezone.utc).isoformat(),status='healthy')
                MANIFEST.write_text(json.dumps(state,indent=2)+'\n')
                print(json.dumps(dict(status='healthy',server_pid=child.pid,port=18700)),flush=True)
                return
        except requests.RequestException:
            pass
        time.sleep(5)
    state.update(at=datetime.now(timezone.utc).isoformat(),status='startup_failed',exit_code=child.returncode)
    MANIFEST.write_text(json.dumps(state,indent=2)+'\n')
    raise RuntimeError('Local RRM startup failed; see its saved log.')


if __name__=='__main__':
    main()
