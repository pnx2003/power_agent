"""Keep the twelve host slots shared with already running non-Automation jobs."""
import fcntl,json,time
from pathlib import Path
from scripts.queue_skills_tuning_round416 import read,write
ROOT=Path('/cpfs01/pnx/power_agent');RUN=ROOT/'artifacts/automation_concurrency12_round474_20261101';SLOTS=ROOT/'artifacts/automationbench_search_round468_20261101/request_slots'
held={}
while True:
 lanes=read(ROOT/'artifacts/paper_skills_round458_20261101/lane_load.json')['lanes'];reserved={}
 for host in ['local','168','169','153','155','140','154','141']:
  other=0 if host=='141' else sum(lanes[host+':'+lane]['active'] for lane in ['baseline','skills'])
  other=min(12,other);reserved[host]=other
  wanted={(host,i) for i in range(12-other,12)}
  for key in [key for key in held if key[0]==host and key not in wanted]:held.pop(key).close()
  for key in sorted(wanted):
   if key in held:continue
   stream=(SLOTS/f'host_{key[0]}_{key[1]}').open('a')
   try:fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
   except BlockingIOError:stream.close();continue
   held[key]=stream
 write(RUN/'shared_admission.json',dict(at=time.time(),total_per_host_target=12,already_running_other_requests=reserved,slots_reserved=len(held)))
 time.sleep(1)
