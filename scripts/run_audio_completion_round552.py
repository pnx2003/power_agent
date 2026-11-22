"""Run a missing-only official evaluation; preserve all historical outcomes."""
import argparse,fcntl,json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path('/cpfs01/pnx/power_agent');sys.path.insert(0,str(ROOT));RUN=ROOT/'artifacts/experiment_completion_round480_20261101'
from scripts.queue_skills_tuning_round416 import environment,read,write
PY=ROOT/'artifacts/clawarena_team_env_round305/bin/python';PAPER_PY=ROOT/'.venvs/paper_baselines_round401/bin/python';GLM_PY=ROOT/'.venvs/glm_runtime_round457/bin/python'
def main():
 p=argparse.ArgumentParser();p.add_argument('--job',type=Path,required=True);a=p.parse_args();job=read(a.job);folder=a.job.parent
 with (folder/'coordinator.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  if not job['tasks']:write(folder/'status.json',dict(phase='reused_complete',reused=len(job['reused'])));return
  if job.get('wait_for_skills_round480'):
   while True:
    states=[read(Path(x['folder'])/'migration_supervisor.json') or read(Path(x['folder'])/'skills_supervisor.json') for x in read(RUN/'skills_resume_registration.json')['jobs']]
    if all(x and x.get('exit_code') is not None for x in states):break
    write(folder/'status.json',dict(phase='queued_after_skills',at=time.time()));time.sleep(20)
  gateway_job=dict(job,benchmark='clawarena' if job['benchmark']=='clawarena_audio' else 'skillsbench',evaluation_benchmark=job['benchmark'])
  if job['benchmark']=='clawarena_audio':gateway_job['tasks']=job['all_audio_tasks']
  write(folder/'gateway_job.json',gateway_job)
  env=environment();env.update(RESEARCH_JOB_FILE=str(folder/'gateway_job.json'),RESEARCH_GATEWAY_PORT=str(job['port']),CLAW_GATEWAY_PORT=str(job['port']),SKILLSBENCH_GATEWAY_PORT=str(job['port']),CLAW_PAIRED_DEST=str(folder),SKILLSBENCH_RUN_DIR=str(folder),SKILLSBENCH_CONCURRENCY_PER_ARM=str(job['concurrency']),CLAW_CONCURRENCY_PER_ARM=str(job['concurrency']),SKILLSBENCH_CONCURRENCY_PER_BACKEND=str(max(12,job['concurrency'])),SKILLSBENCH_REQUIRE_READY_PRIMARY='0',QWEN36_PRIMARY_BACKEND='http://109.22.128.141:8000' if job['tag']=='qwen36' else 'http://109.22.128.168:18600',CATEAM_PROVIDER_TIMEOUT_SEC='1200',TOKENIZERS_PARALLELISM='false')
  if job['tag']=='glm':env['GLM145_API_KEY']=read(Path('/cpfs01/pnx/.codex_lhy/glm145_probe_private.json'))['key']
  endpoints=job['endpoints']
  env['QWEN36_PRIMARY_BACKEND']=endpoints[0]
  env.update(QWEN36_BACKENDS=','.join(endpoints),SKILLSBENCH_BACKEND_ALLOWLIST=','.join(endpoints),SKILLSBENCH_READINESS_FILES=str(folder/'unused_readiness.json'))
  for i,e in enumerate(endpoints):write(folder/f'backend_readiness_{i}.json',dict(backend=e,phase='ready',checked_at_epoch=time.time()))
  if job['benchmark']=='clawarena_audio':write(folder/'inventory.json',[dict(scenario_id=t,status='queued') for t in job['all_audio_tasks']])
  else:write(folder/'inventory.json',read(ROOT/'artifacts/automationbench_search_round468_20261101/inventory.json'))
  gateway_python=GLM_PY if job['tag']=='glm' else PAPER_PY if job['policy'] in ['sentry_author','gwa_author','sentinel_author'] else PY
  with (folder/'gateway.log').open('a') as log:g=subprocess.Popen([str(gateway_python),'-u',str(ROOT/'scripts/experiment_gateway_round552.py')],cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log)
  try:
   import httpx
   for _ in range(180):
    if g.poll() is not None:raise RuntimeError('Gateway exited: '+str(folder/'gateway.log'))
    try:
     resp=httpx.get(f'http://127.0.0.1:{job["port"]}/health',trust_env=False,timeout=2)
     if resp.status_code==200:break
    except httpx.HTTPError:pass
    time.sleep(.5)
   else:raise RuntimeError('Gateway did not become ready')
   write(folder/'gateway_verified.json',dict(at=time.time(),health=resp.json(),model=job['model']))
   if job['benchmark']=='clawarena_audio':run_claw(job,folder,env)
   else:run_auto(job,folder,env)
  finally:
   g.terminate();g.wait(timeout=30)
def run_claw(job,folder,env):
 import clawarena_team.scoring.report as report552
 original_collect552=report552.collect_scenario_metadata
 def completed_only552(paths):
  rows,info=original_collect552(paths);root=ROOT/'third_party/ClawArena/ClawArena-Team/data/clawarena-team/scenarios'
  rows=[row for row in rows if row.get('finished_at') and {v['id'] for v in row.get('rounds',[])}=={v['id'] for v in read(root/row['scenario_id']/'questions.json')}]
  return rows,info
 report552.collect_scenario_metadata=completed_only552
 import yaml
 from scripts import run_research_supplement_round326 as helper
 template=folder/'claw_template/thought05';template.mkdir(parents=True,exist_ok=True)
 old=ROOT/'artifacts/completion_rebalance_round433_20261031/audio_campaign/claw_template/thought05'
 config=yaml.safe_load((old/'config.yaml').read_text())
 for role in ['llm','vlm']:config['model_pool'][role]['model_id']=job['model']
 config['model_pool']['omni']=read(RUN.parent/'qwen_gemma_rebalance_round478_20261101/gemma/validated_omni_config.json')
 config['model_pool']['omni']['api_base']=job['omni_api_base552']
 (template/'config.yaml').write_text(yaml.safe_dump(config,sort_keys=False));model=read(old/'main_model.json');model['main']['model_id']=job['model'];write(template/'main_model.json',model)
 helper.D=folder;helper.PORT=job['port'];helper.CLAW=template.parent;helper.PYTHON=PY
 # Full public task list gives every arm the same per-scenario seed indices.
 evaluation=dict(job,benchmark='clawarena',scenario_concurrency=job['concurrency'])
 result=helper.claw_job(folder,evaluation,env,{})
 from clawarena_team.scoring.report import collect_scenario_metadata
 rows,_=collect_scenario_metadata([folder/'runs']);expected=ROOT/'third_party/ClawArena/ClawArena-Team/data/clawarena-team/scenarios';complete={r['scenario_id'] for r in rows if {x['id'] for x in r['rounds']}=={x['id'] for x in read(expected/r['scenario_id']/'questions.json')}}
 result.update(completed_units=len(complete),planned=len(job['tasks']),reused=len(job['reused']))
 if complete!=set(job['tasks']):result['phase']='needs_attention'
 write(folder/'status.json',result);write(folder/'terminal.json',result)
def auto_scores(folder):
 selected={}
 for p in sorted(folder.glob('attempt*.completed.jsonl')):
  for line in p.open():
   if not line.endswith('\n'):continue
   x=json.loads(line);info=x.get('info') or {};info=json.loads(info) if isinstance(info,str) else info
   if not x.get('error') and not (x.get('_debug') or {}).get('errors') and info.get('task_name'):selected.setdefault(info['task_name'],dict(raw=x,source=str(p)))
 return selected
def run_auto(job,folder,env):
 from scripts.search_automationbench_round468 import OFFICIAL,BENCH
 official=dict(env,PYTHONPATH=':'.join([str(BENCH/'.venv/lib/python3.13/site-packages'),str(BENCH),str(ROOT)]),OPENAI_API_KEY='EMPTY')
 attempted=0
 existing=[int(p.name.split(".")[0][7:]) for p in folder.glob("attempt*.json") if p.name.split(".")[0][7:].isdigit()]
 first=max(existing,default=0)+1
 for attempt in range(first,first+3):
  selected=auto_scores(folder);pending=[t for t in job['tasks'] if t not in selected]
  if not pending:break
  # Author baselines first validate the same first pending task, then continue.
  tasks=pending[:1] if job['policy'] in ['sentry_author','gwa_author','sentinel_author'] and not selected else pending
  output=folder/f'attempt{attempt}.json';command=[OFFICIAL,'-u',str(ROOT/'scripts/run_automationbench_round439.py'),'--model',job['model'],'--base-url',f'http://127.0.0.1:{job["port"]}/thought05/automationbench/v1','--api-key','EMPTY','--toolset','api','--domains','all','--tasks',','.join(tasks),'--max-steps','50','--max-concurrent',str(job['concurrency']),'--save-every','1','--export-json',str(output)]
  with (folder/f'attempt{attempt}.log').open('a') as log:
   p=subprocess.Popen(command,cwd=ROOT,env=official,stdin=subprocess.DEVNULL,stdout=log,stderr=log)
   while p.poll() is None:
    selected=auto_scores(folder);write(folder/'status.json',dict(at=time.time(),phase='running',completed=len(selected),planned=len(job['tasks']),evaluation_pid=p.pid));time.sleep(10)
  selected=auto_scores(folder)
  if len(tasks)==1 and not selected:raise RuntimeError('Official author smoke failed; full run not launched')
 selected=auto_scores(folder);write(folder/'selected_results.json',dict(tasks=[dict(name=k,**v) for k,v in selected.items()]))
 write(folder/'status.json',dict(phase='finished' if len(selected)==len(job['tasks']) else 'needs_attention',completed=len(selected),planned=len(job['tasks'])))
if __name__=='__main__':main()
