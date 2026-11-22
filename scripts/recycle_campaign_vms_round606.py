"""Return only idle finished campaign VMs to the exclusive Skills reuse pool."""
import json,time
from functools import lru_cache
from pathlib import Path
from power_agent.skills_vm_pool_round376 import locked
P=Path('/cpfs01/pnx/power_agent/artifacts/qwen35_evidence_priority_round593_20261114')
def read(p):
 try:return json.loads(p.read_text())
 except (OSError,ValueError):return {}
@lru_cache(maxsize=8192)
def launch_session(path):
 return read(Path(path)/'launch.json').get('session_id')

def main():
 offered=0
 while True:
  candidates=[]
  for root in [P/'jobs',P/'skills_followup598/jobs',P/'skills_seed111_full599/jobs',P/'seed0_round605/jobs',P/'paired_controls608/jobs']:
   for folder in root.iterdir():
    rows=read(folder/'manifest.json').get('rows',[])
    cached_by_session={}
    for result in rows:
     if not result.get('valid'):continue
     sid=(result.get('cached_image_round394') or {}).get('session_id')
     attempt=result.get('attempt_directory')
     if not sid and attempt:sid=launch_session(attempt)
     if sid:cached_by_session.setdefault(sid,set()).add(result['task'])
    for name,w in read(folder/'retry_controller_round315.json').get('workers',{}).items():
     sid=w.get('session_id')
     if w.get('phase')=='finished' and sid and not any(r.get('worker')==name and r.get('phase')=='running' for r in rows):candidates.append((folder,sid,cached_by_session.get(sid,set())))
  with locked() as pool:
   for folder,sid,completed_tasks in candidates:
    row=pool['sessions'].get(sid)
    if row and row.get('owner')!=str(folder):continue
    entry=pool['sessions'].setdefault(sid,{})
    entry.update(source=str(folder),owner='primary-pool',released_finished_worker606=True)
    entry['prepared_tasks']=sorted(set(entry.get('prepared_tasks',[]))|completed_tasks)
    for cached in (folder/'image_restore607').glob('*.json'):
     prepared=read(cached)
     if prepared.get('phase')=='ready' and prepared.get('session_id')==sid:
      tasks=entry.setdefault('prepared_tasks',[])
      if prepared['task'] not in tasks:tasks.append(prepared['task'])
    offered+=1
  p=P/'tb_capacity606/vm_recycling_status.json';tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(dict(at=time.time(),offered_since_start=offered,finished_only=True),indent=2));tmp.replace(p)
  time.sleep(30)
if __name__=='__main__':main()
