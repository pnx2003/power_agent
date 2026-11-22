"""Resume only missing outcomes in the requested model campaign."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path('/cpfs01/pnx/power_agent');D=ROOT/'artifacts/glm_new_benchmarks_round548_20261107'
def read(path):return json.loads(path.read_text()) if path.exists() else {}
def main():
    global D
    parser=argparse.ArgumentParser();parser.add_argument('--campaign-dir',type=Path,default=D)
    D=parser.parse_args().campaign_dir
    for key in list(os.environ):
        if key.lower() in ('http_proxy','https_proxy','all_proxy'):os.environ.pop(key)
    os.environ.update(PYTHONPATH=str(ROOT),AGENTBAY_LOG_LEVEL='CRITICAL',PYTHONUNBUFFERED='1')
    protocol=read(D/'protocol.json');children={};restarts={'deepswe':0,'saas':0}
    while True:
        pending={};active={};rows=[]
        for kind in restarts:
            remaining=0
            for job in protocol[kind+'_jobs']:
                valid={}
                for path in sorted((Path(job['folder'])/'tasks').glob('*/outcome_*.json')):
                    value=read(path)
                    if value.get('valid'):valid.setdefault(value['task'],value)
                n=len(set(job['tasks'])&set(valid));remaining+=len(job['tasks'])-n
                rows.append(dict(benchmark=kind,arm=job['arm'],completed=n,planned=len(job['tasks'])))
            pending[kind]=remaining
            state=read(D/(kind+'_supervisor.json'));path=Path('/proc')/str(state.get('child_pid',0))/'cmdline'
            try:active[kind]=b'run_glm_new_benchmarks_round548.py' in path.read_bytes()
            except OSError:active[kind]=False
            child=children.get(kind)
            if child and child.poll() is not None:child.wait();children.pop(kind)
            if remaining and not active[kind] and kind not in children and restarts[kind]<protocol.get('infrastructure_retry_limit',3):
                python=ROOT/('.venvs/new_benchmarks_round537/bin/python' if kind=='deepswe' else 'artifacts/clawarena_team_env_round305/bin/python')
                with (D/(kind+'_queue.log')).open('ab') as log:
                    children[kind]=subprocess.Popen([str(python),str(ROOT/'scripts/process_supervisor_round457.py'),
                        '--state',str(D/(kind+'_supervisor.json')),'--',str(python),
                        str(ROOT/'scripts/run_glm_new_benchmarks_round548.py'),'--benchmark',kind,'--campaign-dir',str(D)],
                        cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
                restarts[kind]+=1;active[kind]=True
        phase='complete' if not any(pending.values()) and not any(active.values()) else 'running'
        if any(pending.values()) and not any(active.values()) and not children:phase='needs_attention'
        value=dict(at=time.time(),phase=phase,jobs=rows,active=active,infrastructure_restarts=restarts,
            reuse='First valid outcome retained, including zero; restart only missing outcomes')
        target=D/'status.json';temp=target.with_suffix('.tmp');temp.write_text(json.dumps(value,indent=2));temp.replace(target)
        if phase!='running':
            for child in children.values():child.wait()
            return
        time.sleep(30)

if __name__=='__main__':main()
