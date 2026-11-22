"""Remote preparation/handoff worker, launched on a model host by its owner.

Preparing a remote node does NOT declare the existing local queue migrated.
A separate handoff marker is required after the old writers are stopped.
"""
import argparse
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.run_sentry_baseline_round400 import write
DIRECTORY=ROOT/'artifacts/remote_queue_handoff_round403_20261027'


def listening(port):
    with socket.socket() as stream:
        stream.settimeout(1)
        return stream.connect_ex(('127.0.0.1',port))==0


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--node',choices=['145','147','160'],required=True)
    args=parser.parse_args();folder=DIRECTORY/args.node;folder.mkdir(parents=True,exist_ok=True)
    env=dict(os.environ)
    for key in list(env):
        if key.lower() in ['http_proxy','https_proxy','all_proxy']:env.pop(key)
    children=[]
    def launch(script,arguments,logname):
        log=(folder/logname).open('a')
        child=subprocess.Popen([sys.executable,str(ROOT/'scripts'/script),*arguments],cwd=ROOT,env=env,
            stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        log.close();children.append(child);return child
    if not listening(18844):
        launch('dlc_download_proxy_round353.py',['--cache-dir',str(folder/'download_cache'),'--port','18844'],'proxy.log')
    if args.node!='145' and not listening(19851):
        launch('serve_baseline_embeddings_round401.py',[],'embeddings.log')
    ready=dict(node=args.node,host=socket.gethostname(),pid=os.getpid(),python=sys.executable,
        at=time.time(),phase='prepared_waiting_for_handoff',queue_started=False,
        local_machine_failure_independence_confirmed=False)
    write(folder/'ready.json',ready)
    process=None
    while True:
        marker=folder/'handoff.json'
        if marker.exists() and process is None:
            authorization=json.loads(marker.read_text())
            if authorization.get('old_local_writers_stopped') is True:
                script='queue_glm_benchmarks_round403.py' if args.node=='145' else 'queue_paper_baselines_round402.py'
                process=launch(script,['--run'],'queue.log')
                ready.update(phase='queue_started',queue_started=True,queue_pid=process.pid)
        if process is not None and process.poll() is not None:
            ready.update(phase='queue_exited',exit_code=process.returncode)
        ready.update(at=time.time(),asset_proxy_ready=listening(18844),
            embedding_service_ready=listening(19851) if args.node!='145' else None)
        write(folder/'ready.json',ready)
        time.sleep(20)


if __name__=='__main__':main()
