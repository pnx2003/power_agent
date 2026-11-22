"""Open bulk admission only after the official ACP agent completes a tool round trip."""
import json
import os
from pathlib import Path
import subprocess
import time
from datetime import datetime,timezone

ROOT=Path('/cpfs01/pnx/power_agent')
D=ROOT/'artifacts/skillsbench_official_round312_20261019'

def save(name,value):
    path=D/name;temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');temp.replace(path)

def main():
    repair=json.loads((D/'proxy_repair_round318.json').read_text())
    assert repair['phase']=='repaired' and repair['repaired']==24
    old=json.loads((D/'manifest_before_proxy_fix_round318.json').read_text())['rows']
    pilot=next(r for r in old if r.get('worker')=='base-7' and r['phase']=='running')
    started=datetime.now(timezone.utc).isoformat()
    env=dict(os.environ,SKILLSBENCH_RETRY_TAG='round318',SKILLSBENCH_PILOT_WORKER=pilot['worker'],SKILLSBENCH_PILOT_TASK=pilot['task'])
    child=subprocess.Popen(['/cpfs01/pnx/miniconda3/envs/tb2.1/bin/python','-u',str(ROOT/'scripts/run_skillsbench_retry_round315.py')],
        cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=(D/'retry_controller_round318.log').open('a'),stderr=subprocess.STDOUT,start_new_session=True)
    save('pilot_model_route_round318.json',dict(at=started,phase='verifying',controller_pid=child.pid,worker=pilot['worker'],task=pilot['task']))
    while True:
        if child.poll() is not None:raise RuntimeError('Retry controller exited before pilot verification')
        # A subsequent request that restores a returned tool call proves that ACP
        # consumed the model response, executed its tool, and sent full history back.
        path=D/'history_normalization.jsonl'
        records=[json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
        proof=next((r for r in records if r['at']>=started and r['arm']=='base' and r['scenario']==pilot['task'] and r.get('restored_assistant_turns',0)>0),None)
        if proof:
            physical=[json.loads(line) for line in (D/'physical_calls.jsonl').read_text().splitlines()]
            successes=[r for r in physical if r['at']>=started and r['arm']=='base' and r['scenario']==pilot['task'] and r.get('status')==200]
            if successes:
                save('model_route_verified_round318.json',dict(at=datetime.now(timezone.utc).isoformat(),passed=True,
                    official_agent_round_trip=True,history=proof,successful_model_calls=len(successes),controller_pid=child.pid))
                save('pilot_model_route_round318.json',dict(at=started,phase='verified_bulk_released',controller_pid=child.pid,worker=pilot['worker']))
                print('Official ACP model/tool/history round trip verified; bulk admission released',flush=True)
                return
        time.sleep(5)

if __name__=='__main__':main()
