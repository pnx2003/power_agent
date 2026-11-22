"""Compact completed request history for already-running legacy actors."""
import fcntl
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path('/cpfs01/pnx/power_agent')
sys.path.insert(0,str(ROOT))
from scripts import shared_endpoint_actor_reservations as registry

R=ROOT/'artifacts/progress_exploration_round355_20261025'


def main():
    with registry.REGISTRY.with_suffix('.maintenance.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            started=time.monotonic()
            data=registry.snapshot(include_released_history=False)
            report=dict(at=registry.utc(),pid=os.getpid(),active_claims=len(data['reservations']),
                recent_releases=len(data['released']),archived_releases=data.get('archived_release_count',0),
                working_bytes=registry.REGISTRY.stat().st_size,seconds=time.monotonic()-started)
            path=R/'request_registry_status.tmp';path.write_text(json.dumps(report,indent=2)+'\n')
            path.replace(R/'request_registry_status.json')
            time.sleep(5)


if __name__=='__main__':main()
