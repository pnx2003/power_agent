"""Hold newly freed actor slots while a confirmed inference endpoint is down."""
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import httpx
from scripts.shared_endpoint_actor_reservations import acquire,release

API='http://109.22.128.145:18600/v1'
STATE=ROOT/'artifacts/remote145_unavailable_admission_guard_round78_20261013.json'


def main():
    held=[];previous=None
    with httpx.Client(trust_env=False,timeout=3.)as client:
        try:
            while True:
                try:
                    response=client.get(API.removesuffix('/v1')+'/health')
                    available=response.status_code==200;health=str(response.status_code)
                except httpx.HTTPError as error:
                    available=False;health=type(error).__name__
                if available:
                    for reservation in held:release(reservation['token'],'endpoint_health_recovered')
                    STATE.write_text(json.dumps(dict(pid=os.getpid(),phase='released_endpoint_recovered',health=health,
                        held_slots=0,live_actors_interrupted=False),indent=2)+'\n');return
                for pool in('full','validation'):
                    for i in range(4):
                        job=f'remote145-unavailable-{pool}-{i}-round78'
                        if any(r['job']==job for r in held):continue
                        reservation=acquire(API,1,job,'tb21-unavailable-'+pool)
                        if reservation:held.append(reservation)
                record=dict(pid=os.getpid(),phase='holding_newly_freed_slots',health=health,held_slots=len(held),
                    endpoint=API,live_actors_interrupted=False,automatically_release_on_health_200=True)
                if record!=previous:
                    STATE.write_text(json.dumps(record,indent=2)+'\n');previous=record
                time.sleep(.5)
        finally:
            for reservation in held:release(reservation['token'],'availability_guard_terminal')


if __name__=='__main__':main()
