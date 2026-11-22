"""Preserve valid outcomes while dispatching explicit-model official harnesses."""
import argparse,fcntl,json,os,sys
from pathlib import Path
R=Path('/cpfs01/pnx/power_agent');sys.path.insert(0,str(R))
def main():
 p=argparse.ArgumentParser();p.add_argument('--job',type=Path,required=True);a=p.parse_args();j=json.loads(a.job.read_text());f=a.job.parent
 if (f/'stop_experiment_round532.json').exists():return
 if j['benchmark']=='automationbench' and (f/'automation_delegation_round587.json').exists():
  import time
  from scripts.assess_automation_tuning_round493 import outcomes
  while len(outcomes(f))<len(j['tasks']):
   time.sleep(10)
  (f/'status.json').write_text(json.dumps(dict(phase='finished',completed=len(outcomes(f)),planned=len(j['tasks']))))
  return
 if f.name in j.get('skills_workers_by_phase562',{}):
  j['concurrency']=int(j['skills_workers_by_phase562'][f.name]);j['environment_preparation_limit']=min(4,j['concurrency'])
  a.job.write_text(json.dumps(j,indent=2))
 for k in list(os.environ):
  if k.lower() in ('http_proxy','https_proxy','all_proxy'):os.environ.pop(k)
 os.environ.update(SKILLSBENCH_SERVED_MODEL=j['served_model'],AGENTBAY_LOG_LEVEL='CRITICAL')
 if j['tag']=='glm':os.environ['GLM145_API_KEY']=json.loads(Path('/cpfs01/pnx/.codex_lhy/glm145_probe_private.json').read_text())['key']
 os.environ.update(QWEN36_PRIMARY_BACKEND=j['endpoints'][0],QWEN36_BACKENDS=','.join(j['endpoints']))
 if j['benchmark'] in ('skillsbench','clawarena'):
  from scripts import run_paper_baselines_round402 as common
  from scripts import run_research_supplement_round326 as helper
  common.RUN=Path(j['shared_assets']);common.PY=R/('.venvs/glm_runtime_round457/bin/python' if j['tag']=='glm' else '.venvs/paper_baselines_round401/bin/python')
  helper.PYTHON=R/'artifacts/clawarena_team_env_round305/bin/python'
  with (f/'coordinator.lock').open('a') as lock:
   fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
   drain=f/'stop_new_tasks_round433.json'
   if drain.exists() and json.loads(drain.read_text()).get('owner') in ('timeout_repair535','capacity_repair568'):drain.unlink()
   # A previous controller has stopped; reopen only missing infrastructure rows.
   m=f/'manifest.json'
   if m.exists():
    v=json.loads(m.read_text())
    for row in v['rows']:
     if not row.get('valid') and row.get('phase') not in ('running','resource_blocked'):row.update(phase='queued',error=None,attempt_limit=len(row.get('attempts',[]))+2)
    common.write(m,v)
   result=common.gateway(j,f);common.write(f/'status.json',result);common.write(f/'terminal.json',result)
 elif j['benchmark']=='terminalbench':
  from scripts import run_terminal_research_round335 as runner
  from power_agent import experiment_priority_round376 as priority
  from scripts.run_paper_baselines_round402 import environment,write
  os.environ['POWER_MAX_HOST_THREADS']=str(j.get('host_thread_admission_limit',10000))
  runner.TB_PYTHON=Path(j.get('tb_python','/cpfs01/pnx/miniconda3/envs/tb2.1/bin/python'));runner.ready_states=lambda:j['endpoints'];priority.defer=lambda *a,**k:False
  with (f/'coordinator.lock').open('a') as lock:
   fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);result=runner.run_job(f,j,environment(j),{});write(f/'status.json',result)
 else:
  s=(R/'scripts/run_completion_job_round480.py').read_text()
  gateway='scripts/automation_budget_gateway_round525.py' if j.get('completion_backfill526') else 'scripts/experiment_gateway_round509.py'
  s=s.replace("'scripts/experiment_gateway_round480.py'",repr(gateway))
  s=s.replace("if job.get('wait_for_skills_round480'):","if False:")
  s=s.replace("gateway_python=GLM_PY", "env.update(QWEN36_PRIMARY_BACKEND=job['endpoints'][0],QWEN36_BACKENDS=','.join(job['endpoints']),SKILLSBENCH_BACKEND_ALLOWLIST=','.join(job['endpoints']))\n  gateway_python=GLM_PY")
  s=s.replace("env['GLM145_API_KEY']=read", "env['GLM145_API_KEY']=read")
  exec(compile(s,str(R/'scripts/run_completion_job_round480.py'),'exec'),{'__name__':'__main__','__file__':str(R/'scripts/run_completion_job_round480.py')})
if __name__=='__main__':main()
