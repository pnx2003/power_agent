"""Restart only phantom-adopted coordinators; preserve actual in-flight trials."""
import collections,fcntl,json,os,signal,socket,subprocess,sys,time
from pathlib import Path
R=Path('/cpfs01/pnx/power_agent');D=R/'artifacts/tb_process_repair_round545_20261107';P=R/'artifacts/clawarena_team_env_round305/bin/python';D.mkdir(exist_ok=True)
def read(p):return json.loads(p.read_text()) if p.exists() else {}
def live_trial(f,row):
 p=Path('/proc')/str(row.get('pid'))/'cmdline'
 try:args=p.read_bytes().split(b'\0')
 except OSError:return False
 return row['name'].encode() in args and str(f/'terminal_manifest.json').encode() in args

def launch(f):
 with (f/'coordinator.lock').open('a') as lock:
  try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  except BlockingIOError:return False
  spec=read(f/'job.json');spec.update(endpoint='http://109.22.117.207:18620',endpoints=['http://109.22.117.207:18620'],attempt_limit=3,unstarted_attempt_offsets=dict(collections.Counter(r['task'] for r in read(f/'terminal_manifest.json').get('rows',[]))))
  with socket.socket() as sock:sock.bind(('127.0.0.1',0));spec['port']=sock.getsockname()[1]
  (f/'job.json').write_text(json.dumps(spec,indent=2))
 env={k:v for k,v in os.environ.items() if k.lower() not in ('http_proxy','https_proxy','all_proxy')};env.update(PYTHONPATH=str(R),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',AGENTBAY_LOG_LEVEL='CRITICAL',LITELLM_LOCAL_MODEL_COST_MAP='True')
 with (f/'process_repair545.log').open('ab') as log:
  c=subprocess.Popen([str(P),str(R/'scripts/process_supervisor_round457.py'),'--state',str(f/'process_repair545_supervisor.json'),'--',str(P),str(R/'scripts/run_original_missing_tb_round542.py'),'--job',str(f/'job.json')],cwd=R,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
 return c

def retire(f):
 state=f/'completion542_supervisor.json';d=read(state);pid=d.get('supervisor_pid');p=Path('/proc')/str(pid)/'cmdline'
 if pid and p.exists() and str(state).encode() in p.read_bytes():os.kill(pid,signal.SIGTERM)
 for _ in range(150):
  p=Path('/proc')/str(pid)/'stat'
  if not p.exists() or p.read_text().rsplit(')',1)[1].split()[0]=='Z':return
  time.sleep(.2)
 raise RuntimeError('Old coordinator did not release its process tree')

def main():
 root=R/'artifacts/experiment_completion_round480_20261101/tb_jobs';children=[]
 for name in ['qwen35_fixed_base','qwen35_ablate_tb_no_loop404']:
  f=root/name
  if any(live_trial(f,r) for r in read(f/'terminal_manifest.json').get('rows',[])):continue
  retire(f);c=launch(f)
  if c:children.append(c)
 for name in ['qwen35_ablate_tb_no_error_trigger404','qwen35_ablate_tb_presence_only404']:
  c=launch(root/name)
  if c:children.append(c)
 f=root/'qwen35_ablate_tb_no_adaptive404'
 current=[r for r in read(f/'terminal_manifest.json').get('rows',[]) if live_trial(f,r)]
 (D/'status.json').write_text(json.dumps(dict(at=time.time(),started=len(children),preserved_real_trials=[r['name'] for r in current],phase='waiting_for_actual_verifiers'),indent=2))
 while any(live_trial(f,r) for r in current):time.sleep(20)
 retire(f);c=launch(f)
 if c:children.append(c)
 (D/'status.json').write_text(json.dumps(dict(at=time.time(),started=len(children),phase='reconciled'),indent=2))
 for c in children:c.wait()
if __name__=='__main__':main()
