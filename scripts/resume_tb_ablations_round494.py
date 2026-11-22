"""Resume only missing TB ablation scores with existing dependency preparation."""
import collections,json,os,subprocess,time,sys
from pathlib import Path
R=Path('/cpfs01/pnx/power_agent');A=R/'artifacts';D=A/'tb_ablation_resume_round494_20261102';D.mkdir(exist_ok=True)
PY=A/'qwen35_resume_round482_20261102/tb_python';env=dict(os.environ,PYTHONPATH=str(R),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',RESEARCH_BACKGROUND_JOB='1')
for k in list(env):
 if k.lower() in ('http_proxy','https_proxy','all_proxy'):env.pop(k)
sys.path.insert(0,str(R))
from scripts.run_terminal_research_round335 import first_valid
jobs=[]
for name in ['qwen35_ablate_tb_no_loop404','qwen35_ablate_tb_no_error_trigger404','qwen35_ablate_tb_no_adaptive404','qwen35_ablate_tb_presence_only404']:
 f=A/'experiment_completion_round480_20261101/tb_jobs'/name;p=f/'job.json';j=json.loads(p.read_text());m=json.loads((f/'terminal_manifest.json').read_text());valid=first_valid(m);pending=[t for t in j['tasks'] if t not in valid]
 if not pending:continue
 # Refuse a duplicate coordinator; leave existing experiments untouched.
 import fcntl
 with (f/'coordinator.lock').open('a') as lock:
  try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  except BlockingIOError:jobs.append(dict(job=name,phase='already_running'));continue
 (D/(name+'_job_before.json')).write_text(json.dumps(j,indent=2))
 counts=collections.Counter(r['task'] for r in m['rows']);j.update(cache_transport_round448=True,attempt_limit=1,unstarted_attempt_offsets={t:counts[t] for t in j['tasks']},concurrency=1,live_trial_limit=1,per_backend_live_trial_limit=1,environment_preparation_limit=1)
 p.write_text(json.dumps(j,indent=2))
 with (f/'resume494.log').open('a') as log:
  proc=subprocess.Popen([str(PY),str(R/'scripts/process_supervisor_round457.py'),'--state',str(f/'resume494_supervisor.json'),'--',str(PY),str(R/'scripts/run_completion_tb_round480.py'),'--job',str(p)],cwd=R,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
 jobs.append(dict(job=name,supervisor_pid=proc.pid,pending=pending,valid_preserved=list(valid),additional_infrastructure_attempts_per_missing_task=1,dependency_preparation_enabled=True))
(D/'launch.json').write_text(json.dumps(dict(at=time.time(),jobs=jobs,existing_processes_stopped=0),indent=2));print(json.dumps(jobs))
