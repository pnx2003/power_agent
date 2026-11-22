"""Reassign only the new routing-ablation queue, preserving other experiments."""
import json,os,signal,subprocess,time
from pathlib import Path
R=Path('/cpfs01/pnx/power_agent');A=R/'artifacts';D=A/'parallel_ablations_round500_20261102';OLD=A/'automation_ablations_round499_20261102';preserved={}
for job in json.loads((D/'registration.json').read_text())['jobs']:
 f=Path(job['folder']);seen=set()
 for p in sorted(f.glob('attempt*.completed.jsonl')):
  for l in p.open():
   if not l.endswith('\n'):continue
   x=json.loads(l);i=x.get('info')or{};i=json.loads(i) if isinstance(i,str) else i
   if i.get('task_name') and not x.get('error') and not (x.get('_debug')or{}).get('errors'):seen.add(i['task_name'])
 preserved[job['id']]=sorted(seen)
state=json.loads((OLD/'queue_supervisor.json').read_text());pid=state['supervisor_pid'];cmd=Path('/proc')/str(pid)/'cmdline'
if cmd.exists():
 assert str(OLD).encode() in cmd.read_bytes() and b'process_supervisor_round457.py' in cmd.read_bytes()
 os.kill(pid,signal.SIGTERM)
 for _ in range(150):
  p=Path('/proc')/str(pid)/'stat'
  if not p.exists() or p.read_text().rsplit(')',1)[1].split()[0]=='Z':break
  time.sleep(.2)
 else:raise RuntimeError('Previous routing-ablation supervisor has not exited; other jobs untouched')
(OLD/'delegated_round500.json').write_text(json.dumps(dict(at=time.time(),new_queue=str(D),completed_results_preserved=preserved),indent=2))
PY=A/'clawarena_team_env_round305/bin/python';env=dict(os.environ,PYTHONPATH=str(R),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
for k in list(env):
 if k.lower() in ('http_proxy','https_proxy','all_proxy'):env.pop(k)
with (D/'queue.log').open('a') as log:
 p=subprocess.Popen([str(PY),'-u',str(R/'scripts/process_supervisor_round457.py'),'--state',str(D/'queue_supervisor.json'),'--',str(PY),'-u',str(R/'scripts/queue_parallel_ablations_round500.py')],cwd=R,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
(D/'launch.json').write_text(json.dumps(dict(at=time.time(),supervisor_pid=p.pid,preserved=preserved,reassigned_only_new_ablation_supervisor=pid,other_experiments_stopped=0),indent=2));print(json.dumps(dict(supervisor_pid=p.pid,preserved_counts={k:len(v) for k,v in preserved.items()},other_experiments_stopped=0)))
