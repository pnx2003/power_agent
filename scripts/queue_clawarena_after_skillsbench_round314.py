"""Start the prepared fresh paired run after all eligible SkillsBench trials finish."""
import json
import os
from pathlib import Path
import subprocess
import time
from datetime import datetime,timezone

ROOT=Path('/cpfs01/pnx/power_agent')
SKILLS=ROOT/'artifacts/skillsbench_official_round312_20261019'
DEST=ROOT/'artifacts/clawarena_team_paired_round314_20261019'
PYTHON=ROOT/'artifacts/clawarena_team_env_round305/bin/python'

def write(phase,**fields):
    path=DEST/'queue.json';temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(dict(at=datetime.now(timezone.utc).isoformat(),phase=phase,queue_pid=os.getpid(),
        predecessor=str(SKILLS),backends=['http://127.0.0.1:18610','http://109.22.128.141:18600','http://109.22.128.149:18600'],
        per_backend_concurrency=8,combined_concurrency=24,**fields),ensure_ascii=False,indent=2)+'\n')
    temp.replace(path)

def ready(rows,admission_finished):
    eligible=[r for r in rows if r['phase']!='resource_blocked']
    return admission_finished and bool(eligible) and all(r['phase'] in ('terminal','infrastructure_error') for r in eligible)

def main():
    if (DEST/'launch.json').exists():raise RuntimeError('Queued run already launched')
    while True:
        rows=json.loads((SKILLS/'manifest.json').read_text())['rows']
        counts={phase:sum(r['phase']==phase for r in rows) for phase in {r['phase'] for r in rows}}
        if ready(rows,(SKILLS/'admission_finished.json').exists()):break
        write('waiting_for_skillsbench',predecessor_counts=counts)
        time.sleep(30)
    child=subprocess.Popen([str(PYTHON),'-u',str(ROOT/'scripts/run_clawarena_paired_round314.py')],cwd=ROOT,
        stdin=subprocess.DEVNULL,stdout=(DEST/'controller.log').open('a'),stderr=subprocess.STDOUT,start_new_session=True)
    write('running',controller_pid=child.pid,predecessor_counts=counts)
    code=child.wait()
    write('finished' if code==0 else 'failed',controller_pid=child.pid,exit_code=code,predecessor_counts=counts)

if __name__=='__main__':main()
