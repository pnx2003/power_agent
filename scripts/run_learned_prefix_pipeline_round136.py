"""Continue the registered learned-value pilot after remote model recovery."""
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path('/cpfs01/pnx/power_agent');sys.path.insert(0,str(ROOT))
from scripts.shared_endpoint_actor_reservations import process_live
from scripts.tb21_learned_prefix_pilot_round136 import prepare,schedule,MANIFEST,QUEUE,ENDPOINT
ART=ROOT/'artifacts';STATE=ART/'learned_prefix_pipeline_round136_20261016.json'
DENSE=ART/'dense_prefix_value_round135_20261016'

def save(state):
    state['at']=datetime.now(timezone.utc).isoformat()
    temporary=STATE.with_suffix('.tmp');temporary.write_text(json.dumps(state,indent=2)+'\n');temporary.replace(STATE)

def release_legacy_admission():
    path=ART/'prefix_value_paused_endpoints_round129_20261016.json'
    paused=json.loads(path.read_text());paused.pop(ENDPOINT,None)
    temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(paused,indent=2)+'\n');temporary.replace(path)

def main():
    previous=json.loads(STATE.read_text()) if STATE.exists() else {}
    assert not process_live(previous.get('pid'))
    state=dict(pid=os.getpid(),phase='waiting_remote_service_and_fixed_features',planned_online_trials=24)
    save(state)
    while True:
        collection=json.loads((DENSE/'state.json').read_text())
        if collection['phase']=='error':
            state.update(phase='feature_collection_failed',error=collection.get('error'));save(state)
            release_legacy_admission();return
        if collection['phase']=='complete':break
        time.sleep(45)
    state['phase']='fitting_registered_head';save(state)
    with (ROOT/'logs/fit_dense_value_pipeline_round136_20261016.log').open('a') as stream:
        subprocess.run(['/usr/bin/python',str(ROOT/'scripts/fit_dense_prefix_value_round135.py')],check=True,stdout=stream,stderr=subprocess.STDOUT,cwd=ROOT,env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'))
    head=json.loads((DENSE/'value_all_training_tasks.json').read_text())
    # A constant value has exactly the zero-strength sampling distribution.
    # Avoid spending24 task runs on an algebraically identical intervention.
    if head['calibration']['slope']==0.:
        state.update(phase='constant_value_no_intervention',calibration=head['calibration']);save(state)
        release_legacy_admission();return
    m=prepare();state.update(phase='running_registered_online_pilot',manifest=str(MANIFEST),tasks=m['tasks']);save(state)
    schedule(resume=QUEUE.exists())
    state['phase']='online_pilot_terminal';save(state)

if __name__=='__main__':
    try:main()
    except Exception as error:
        state=json.loads(STATE.read_text())
        state.update(phase='pipeline_error_needs_review',error=dict(type=type(error).__name__,message=str(error)));save(state)
        activation=json.loads((ART/'remote147_patch_activation_round134_20261016.json').read_text())
        if activation.get('runtime_patch_loaded'):release_legacy_admission()
        raise
