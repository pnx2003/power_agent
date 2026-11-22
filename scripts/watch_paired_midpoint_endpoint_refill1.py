"""Owned first-pilot observer; no actor replay, SDK/model requests or labels fit."""
import json,time
from pathlib import Path
from datetime import datetime,timezone
from scripts.audit_paired_midpoint_endpoint_refill1 import main as readback,ROOT,OUTPUT,LAUNCH
STATUS=ROOT/'artifacts/paired_midpoint_first_c19_endpoint_refill1_observer_round25_20261012.json'
def main():
    import os
    status=dict(pid=os.getpid(),started_at=datetime.now(timezone.utc).isoformat(),phase='observing_owned_first_two_drivers',launch=str(LAUNCH),interval_seconds=180,actor_replay=False,model_calls=0,VM_calls=0)
    STATUS.write_text(json.dumps(status,indent=2)+'\n')
    while True:
        readback();actual=json.loads(OUTPUT.read_text())
        status.update(last_readback_at=actual['at'],roles=[dict(role=r['role'],pid=r['pid'],stage=r['stage'],process_live=r['process_live'],midpoint_status=r['midpoint_status'],aggregate_returned_tokens=r['aggregate_returned_tokens'],supervised_labels=r['supervised_labels'])for r in actual['roles']])
        if all(not r['process_live']for r in actual['roles']):
            status.update(phase='both_owned_drivers_terminal',ended_at=datetime.now(timezone.utc).isoformat());STATUS.write_text(json.dumps(status,indent=2)+'\n');return
        STATUS.write_text(json.dumps(status,indent=2)+'\n');time.sleep(180)
if __name__=='__main__':main()
