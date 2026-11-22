"""Owned read-only observer, once every180seconds until queue finalizes."""
import json, os, time
from datetime import datetime, timezone
from scripts.audit_paired_midpoint_fixed8_continuation import main as audit, ROOT

OUTPUT = ROOT / 'artifacts/paired_midpoint_fixed8_continuation_observer_round26_20261012.json'

def main():
    if OUTPUT.exists():
        raise RuntimeError('Observer already has a manifest; no duplicate observer')
    record = dict(pid=os.getpid(),started_at=datetime.now(timezone.utc).isoformat(),
        phase='observing_owned_queue',interval_seconds=180,model_calls=0,VM_calls=0,actor_replay=False)
    while True:
        actual = audit()
        record.update(last_readback_at=actual['at'],parent_live=actual['parent_live'],
            parent_phase=actual['parent_phase'],valid_remaining=actual['completed_valid_remaining_pairs'])
        done = actual['parent_phase'] == 'all_remaining14_terminal' or not actual['parent_live']
        if done:
            record.update(phase='owned_queue_finalized_or_owner_ended',ended_at=datetime.now(timezone.utc).isoformat())
        OUTPUT.write_text(json.dumps(record,indent=2)+'\n')
        if done:
            return
        time.sleep(180)

if __name__ == '__main__':
    main()
