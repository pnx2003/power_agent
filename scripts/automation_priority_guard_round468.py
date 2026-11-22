"""Give Skills priority by reserving only this search's own admission slots."""
import fcntl,json,time
from pathlib import Path
ROOT=Path('/cpfs01/pnx/power_agent');RUN=ROOT/'artifacts/automationbench_search_round468_20261101'
from scripts.queue_skills_tuning_round416 import write
held={}
while True:
 load=json.loads((ROOT/'artifacts/paper_skills_round458_20261101/lane_load.json').read_text())['lanes']
 busy=any(v['active']>=3 for k,v in load.items() if k.endswith(':skills'))
 if busy:
  for index in range(4):
   if index in held:continue
   stream=(RUN/'request_slots'/str(index)).open('a')
   try:fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
   except BlockingIOError:stream.close();continue
   held[index]=stream
 else:
  for stream in held.values():stream.close()
  held={}
 write(RUN/'priority_status.json',dict(at=time.time(),skills_busy=busy,automation_slots_paused=len(held),automation_cap=4))
 time.sleep(.5)
