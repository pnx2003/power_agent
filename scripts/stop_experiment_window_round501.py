"""Persistent 15-hour deadline for named supplementary experiment supervisors."""
import fcntl,json,os,signal,subprocess,time
from pathlib import Path
R=Path('/cpfs01/pnx/power_agent');D=R/'artifacts/experiment_window_round501_20261102'
def read(p):return json.loads(p.read_text()) if p.exists() else {}
def owned_pid(path):
 state=read(path);pid=state.get('supervisor_pid')
 if not pid or state.get('exit_code') is not None:return None
 cmd=Path('/proc')/str(pid)/'cmdline'
 if not cmd.exists():return None
 parts=cmd.read_bytes().split(b'\0')
 if str(path).encode() not in parts or not any(p.endswith(b'/process_supervisor_round457.py') for p in parts):return None
 return pid

def finish(reg):
 targets=reg['deadline_targets'];events=[]
 # Stop the continuation producer before the queues it could otherwise refill.
 targets=sorted(targets,key=lambda t:t['role']!='tuning_confirmation_and_full_continuations')
 for target in targets:
  path=Path(target['state']);pid=owned_pid(path)
  if not pid:events.append(dict(role=target['role'],phase='already_finished_or_absent'));continue
  try:os.kill(pid,signal.SIGTERM);events.append(dict(role=target['role'],supervisor_pid=pid,phase='graceful_stop_requested'))
  except ProcessLookupError:events.append(dict(role=target['role'],phase='already_finished'))
 # Each named supervisor owns and reaps only its descendants.
 end=time.monotonic()+40
 while time.monotonic()<end and any(owned_pid(Path(t['state'])) for t in targets):time.sleep(1)
 remaining=[t for t in targets if owned_pid(Path(t['state']))]
 report=dict(at=time.time(),deadline_beijing=reg['deadline_beijing'],events=events,remaining_supervisors=remaining,model_services_stopped=False,original_formal_evaluations_stopped=False,valid_results_preserved=True)
 (D/'deadline_result.json').write_text(json.dumps(report,indent=2))
 env=dict(os.environ)
 for k in list(env):
  if k.lower() in ('http_proxy','https_proxy','all_proxy'):env.pop(k)
 with (D/'final_results_refresh.log').open('a') as log:
  p=subprocess.run(['python',str(R/'scripts/refresh_paper_window_round501.py')],cwd=R,env=env,stdout=log,stderr=log)
 report['paper_refresh_exit_code']=p.returncode;(D/'deadline_result.json').write_text(json.dumps(report,indent=2))

def main():
 reg=read(D/'registration.json')
 with (D/'deadline.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  while time.time()<reg['deadline_epoch']:
   left=reg['deadline_epoch']-time.time();p=D/'deadline_status.tmp';p.write_text(json.dumps(dict(at=time.time(),phase='armed',remaining_seconds=max(0,int(left)),deadline_utc=reg['deadline_utc'],deadline_beijing=reg['deadline_beijing'],targets=len(reg['deadline_targets'])),indent=2));p.replace(D/'deadline_status.json')
   time.sleep(min(15,left))
  finish(reg)
  (D/'deadline_status.json').write_text(json.dumps(dict(at=time.time(),phase='completed',deadline_beijing=reg['deadline_beijing']),indent=2))
if __name__=='__main__':main()
