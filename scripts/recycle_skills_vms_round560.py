"""Return finished phase-validation VMs to the existing exclusive reuse pool."""
import json,time
from pathlib import Path
from power_agent.skills_vm_pool_round376 import offer
R=Path('/cpfs01/pnx/power_agent');D=R/'artifacts/qwen36_skills_phase_round560_20261110'
def read(p):return json.loads(p.read_text()) if p.exists() else {}
def main():
 offered=set()
 while True:
  for p in D.glob('*/*/retry_controller_round315.json'):
   folder=p.parent;s=read(folder/'supervisor.json');m=read(folder/'manifest.json')
   if s.get('exit_code')!=0 or Path('/proc/'+str(s.get('supervisor_pid'))).exists():continue
   if not m.get('rows') or not all(r.get('valid') for r in m['rows']):continue
   for row in read(p).get('workers',{}).values():
    sid=row.get('session_id');key=(str(folder),sid)
    if sid and row.get('phase')=='finished' and row.get('retained_for_retry') and key not in offered:
     offer(sid,folder,once=True);offered.add(key)
  (D/'recycling_status.json').write_text(json.dumps(dict(at=time.time(),offered_count=len(offered)),indent=2))
  statuses=[read(D/name) for name in ['queue_supervisor.json','local_queue_supervisor.json','local_full_supervisor.json','scaleout_supervisor.json']]
  if all(x.get('exit_code') is not None for x in statuses):break
  time.sleep(30)
if __name__=='__main__':main()
