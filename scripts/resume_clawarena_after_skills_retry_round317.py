"""Resume only unfinished ClawArena scenarios after the SkillsBench retry batch."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import httpx

ROOT=Path('/cpfs01/pnx/power_agent')
sys.path.insert(0,str(ROOT))
from scripts import run_clawarena_paired_round314 as run

SKILLS=Path(os.environ.get('SKILLSBENCH_RUN_DIR',str(ROOT/'artifacts/skillsbench_official_round312_20261019')))
GATEWAY_PORTS=[int(port) for port in os.environ.get('SKILLSBENCH_GATEWAY_PORTS','18810,18812').split(',')]

def queue(phase,**fields):
    run.write('queue.json',dict(at=run.now(),phase=phase,queue_pid=os.getpid(),predecessor=str(SKILLS),
        per_backend_concurrency=8,combined_concurrency=24,**fields))

def pending_scenarios():
    eligible=[r['scenario_id'] for r in json.loads((run.DEST/'inventory.json').read_text()) if r['status']=='queued']
    pending={};completed={}
    for arm in run.ARMS:
        rows,_=run.collect_scenario_metadata([run.DEST/arm/'runs'])
        completed[arm]=sorted(r['scenario_id'] for r in rows)
        pending[arm]=[sid for sid in eligible if sid not in completed[arm]]
    return pending,completed

def resume():
    pending,completed=pending_scenarios()
    run.write('resume_round317.json',dict(at=run.now(),pending=pending,completed_preserved=completed,
        policy='Keep completed scenarios; restart each interrupted scenario with the same official runner and configuration'))
    old=json.loads((run.DEST/'launch.json').read_text())
    run.write('launch_before_resume_round317.json',old)
    terminal=run.DEST/'terminal.json'
    if terminal.exists():terminal.replace(run.DEST/'terminal_before_resume_round317.json')
    env=dict(os.environ,CLAW_PAIRED_DEST=str(run.DEST),CATEAM_PROVIDER_TIMEOUT_SEC='1200',NO_PROXY='127.0.0.1,localhost',
        SKILLSBENCH_READINESS_FILES=str(SKILLS/'backend_readiness.json')+','+str(SKILLS/'backend_readiness_149.json'))
    for k in ('http_proxy','https_proxy','all_proxy','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY'):env.pop(k,None)
    gateway=subprocess.Popen([str(run.PYTHON),str(ROOT/'scripts/clawarena_paired_proxy_round314.py')],cwd=ROOT,env=env,
        stdout=(run.DEST/'gateway_resume_round317.log').open('a'),stderr=subprocess.STDOUT)
    children={}
    try:
        for _ in range(120):
            if gateway.poll() is not None:raise RuntimeError('ClawArena resume gateway exited')
            try:
                if httpx.get('http://127.0.0.1:18724/health',timeout=2,trust_env=False).status_code==200:break
            except httpx.TransportError:pass
            time.sleep(.5)
        else:raise RuntimeError('ClawArena resume gateway did not start')
        for arm,selected in pending.items():
            if not selected:continue
            folder=run.DEST/arm
            command=[str(run.PYTHON.parent/'clawarena-team'),'run','-d',str(run.DATA),'-t',','.join(selected),
                '--config',str(folder/'config.yaml'),'-m',(folder/'main_model.json').read_text(),'-c','12','-o',str(folder/'runs')]
            child=subprocess.Popen(command,cwd=ROOT,env=env,stdout=(folder/'resume_round317.log').open('a'),stderr=subprocess.STDOUT)
            children[arm]=child
            run.write(arm+'/resume_launch_round317.json',dict(at=run.now(),pid=child.pid,command=command))
        run.write('launch.json',dict(started_at=run.now(),controller_pid=os.getpid(),gateway_pid=gateway.pid,
            children={a:c.pid for a,c in children.items()},resumed=True,completed_preserved=completed,pending=pending))
        queue('running',controller_pid=os.getpid(),pending=pending)
        while any(child.poll() is None for child in children.values()):
            if gateway.poll() is not None:raise RuntimeError('ClawArena resume gateway exited during evaluation')
            run.analyze(children);time.sleep(30)
        run.analyze(children)
        codes={a:c.returncode for a,c in children.items()}
        run.write('terminal.json',dict(finished_at=run.now(),exit_codes=codes,resumed=True))
        queue('finished' if all(code==0 for code in codes.values()) else 'failed',exit_codes=codes)
    finally:
        for child in children.values():
            if child.poll() is None:child.terminate()
        gateway.terminate();gateway.wait(timeout=30)

def main():
    while True:
        rows=json.loads((SKILLS/'manifest.json').read_text())['rows']
        counts={phase:sum(r['phase']==phase for r in rows) for phase in {r['phase'] for r in rows}}
        if (SKILLS/'admission_finished_retry_round315.json').exists() and not (SKILLS/'repair_followthrough_active_round320.json').exists() and not any(r['phase'] in ('queued','running') for r in rows):
            active=False
            for port in GATEWAY_PORTS:
                try:
                    health=httpx.get(f'http://127.0.0.1:{port}/health',timeout=5,trust_env=False).json()
                    active=active or any(health['active'].values())
                except httpx.ConnectError:pass
            if not active:break
        queue('waiting_for_skillsbench_retry',predecessor_counts=counts)
        time.sleep(30)
    resume()

if __name__=='__main__':main()
