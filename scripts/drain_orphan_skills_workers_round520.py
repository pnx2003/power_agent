"""Drain a cohort with an orphaned row, then resume missing-only under its lock."""
import fcntl,json,os,signal,sys,time
from pathlib import Path
R=Path('/cpfs01/pnx/power_agent');A=R/'artifacts';D=A/'skills_repair_round520_20261105';B=A/'exploration_window_round509_20261103/jobs'
def read(p):return json.loads(p.read_text()) if p.exists() else {}
def main():
 pending={};repaired=[]
 for model in ('glm','qwen35','qwen36'):
  for ph in ('pilot','confirmation','remaining'):
   f=B/f'{model}_skillsbench_coupled_recovery_{ph}_s111';state=read(f/'retry_controller_round315.json').get('workers',{});rows=read(f/'manifest.json').get('rows',[])
   orphan=[r['task'] for r in rows if not r.get('valid') and r['phase']=='running' and state.get(r.get('worker'),{}).get('phase')=='failed']
   if orphan:
    flag=f/'stop_new_tasks_round433.json'
    if flag.exists() and read(flag).get('repair_round')!=520:continue
    flag.write_text(json.dumps(dict(repair_round=520,at=time.time(),reason='Drain current tasks before releasing orphan rows',orphan_tasks=orphan)))
    pending[str(f)]=orphan
   elif read(f/'stop_new_tasks_round433.json').get('repair_round')==520:
    pending[str(f)]=read(f/'stop_new_tasks_round433.json').get('orphan_tasks',[])
 while pending:
  for key,orphan in list(pending.items()):
   f=Path(key);state=read(f/'retry_controller_round315.json').get('workers',{});m=read(f/'manifest.json');rows=m.get('rows',[])
   live=[r for r in rows if not r.get('valid') and r['phase']=='running'
         and state.get(r.get('worker'),{}).get('phase') not in ('failed','finished','drained_duplicate')
         and not (r['task'] in orphan and state.get(r.get('worker'),{}).get('phase') in ('allocating','installing'))]
   if live:continue
   for p in f.glob('*supervisor*.json'):
    s=read(p);pid=s.get('supervisor_pid');cmd=Path(f'/proc/{pid}/cmdline')
    if cmd.exists():
     a=cmd.read_bytes().split(b'\0')
     if str(p).encode() in a and any(x.endswith(b'/process_supervisor_round457.py') for x in a):
      try:os.kill(pid,signal.SIGTERM)
      except ProcessLookupError:pass
   with (f/'coordinator.lock').open('a') as lock:
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:continue
    m=read(f/'manifest.json');reopened=[]
    for r in m.get('rows',[]):
     if not r.get('valid') and r['phase']!='resource_blocked':
      r.update(phase='queued',error=None,attempt_limit=len(r.get('attempts',[]))+2);reopened.append(r['task'])
    p=f/'manifest.json';tmp=p.with_suffix('.repair520.tmp');tmp.write_text(json.dumps(m,indent=2));tmp.replace(p)
    flag=f/'stop_new_tasks_round433.json'
    if read(flag).get('repair_round')==520:flag.unlink()
    repaired.append(dict(folder=str(f),at=time.time(),reopened=reopened));del pending[key]
  (D/'orphan_repair_status.json').write_text(json.dumps(dict(at=time.time(),draining=pending,repaired=repaired),indent=2))
  if pending:time.sleep(15)
if __name__=='__main__':main()
