"""After the current calibration batch drains, retry its environment failures."""
import json
import os
from pathlib import Path
import subprocess
import time

ROOT=Path('/cpfs01/pnx/power_agent')
FOLDER=ROOT/'artifacts/paper_baselines_round402_20261027/jobs/skillsbench_calibration_actor_s111'
OUT=ROOT/'artifacts/skills_environment_repair_round405_20261027'

def live(pid):
    try:return Path(f'/proc/{pid}/stat').read_text().split(') ',1)[1].split()[0]!='Z'
    except FileNotFoundError:return False

if __name__=='__main__':
    original=json.loads((OUT/'recovery_launch.json').read_text())['pid']
    while live(original):time.sleep(30)
    value=json.loads((FOLDER/'manifest.json').read_text())
    retry=0
    for row in value['rows']:
        if not row.get('valid') and row.get('phase')!='resource_blocked':
            row.update(phase='queued',attempt_limit=len(row.get('attempts',[]))+2,
                       calibration_fixture_repair_round405=True,error=None)
            retry+=1
    if retry:
        (FOLDER/'manifest.json').write_text(json.dumps(value,indent=2))
        with (FOLDER/'coordinator.log').open('a') as log:
            child=subprocess.Popen(['/tmp/power-agent-paper-env401/bin/python',
                str(ROOT/'scripts/run_paper_baselines_round402.py'),'--job',str(FOLDER/'job.json')],
                cwd=ROOT,stdout=log,stderr=log,stdin=subprocess.DEVNULL,start_new_session=True)
        (OUT/'post_batch_retry.json').write_text(json.dumps(dict(pid=child.pid,tasks=retry,at=time.time())))
