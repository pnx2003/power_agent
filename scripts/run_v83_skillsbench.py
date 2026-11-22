"""Queue only memory-MH on SkillsBench under the historical official budgets."""
import asyncio,importlib.util,json,os,shutil,subprocess,sys,time
from datetime import datetime,timezone
from pathlib import Path
import yaml,toml
from harbor.models.job.config import JobConfig
from harbor.models.task.config import TaskConfig
from scripts.run_tb21_v79_sampling import ROOT,RUNNER,alive
MANIFEST=ROOT/'artifacts/v83_skillsbench_launch_20261011.json'
SOURCE=ROOT/'artifacts/v83_skillsbench_source_20261011'
TASKS=ROOT/'artifacts/v83_skillsbench_tasks_20261011'
ORIGINAL=Path('/cpfs01/pnx/skillsbench/tasks')
HISTORY=Path('/cpfs01/pnx/skillsbench-runs/qwen36_msa_agentbay_v1_20260920_01/standard-87-v3-official-timeout/manifest.json')

def save(m):
 p=MANIFEST.with_suffix('.tmp');p.write_text(json.dumps(m,indent=2)+'\n');p.replace(MANIFEST)

def agent_slots(cell):
 # Harbor can prepare several environments while serializing AGENT_START.
 # Count the effective actor limit, not the number of prepared trial VMs.
 config=json.loads(Path(cell['config']).read_text())
 trials=config['n_concurrent_trials'];limit=config['agents'][0].get('n_concurrent')
 return min(trials,limit) if limit is not None else trials

def repair_environment_start(cell):
 # Four observed GHCR pulls reached Harbor's 600s startup timeout before
 # AGENT_START. Refill only this infrastructure failure, never scored answers.
 from scripts.analyze_v68_results import result_metadata
 paths=list(Path(cell['job']).glob('*/result.json'))
 if not paths:return False
 latest=max((result_metadata(p) for p in paths),key=lambda r:r['finished_at'] or '')
 if (latest['exception'] or {}).get('exception_type')!='EnvironmentStartTimeoutError':return False
 cfg=json.loads(Path(cell['config']).read_text())
 if cfg['environment_build_timeout_multiplier']!=1.0:return False
 prior={k:cell[k] for k in ('job','config','log','pid')};prior['result']=latest
 cell.setdefault('previous_infrastructure_attempts',[]).append(prior)
 name=cfg['job_name']+'-infra1';cfg.update(job_name=name,environment_build_timeout_multiplier=10.0)
 path=ROOT/'artifacts'/f'{name}.json';JobConfig.model_validate(cfg)
 path.write_text(json.dumps(cfg,indent=2)+'\n')
 cell.update(job=str(ROOT/'jobs'/name),config=str(path),log=str(ROOT/'logs'/f'{name}.log'),
             pid=None,status='prepared',environment_start_timeout_multiplier=10.0)
 return True

def load_helper():
 p='/cpfs01/pnx/AutoResearch/scripts/publish_skillsbench_ghcr_agentbay.py'
 spec=importlib.util.spec_from_file_location('sb_build_context',p);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod

def prepare():
 if MANIFEST.exists():return json.loads(MANIFEST.read_text())
 shutil.copytree(ROOT/'artifacts/v83_long_reply_source_20261011',SOURCE)
 shutil.copyfile(ROOT/'power_agent/skillsbench_environment.py',SOURCE/'power_agent/skillsbench_environment.py')
 TASKS.mkdir();images={};registry=Path('/cpfs01/pnx/skillsbench-runs/ghcr-v1.1')
 for p in [registry/'manifest.json',*(registry/'shards').glob('*.json')]:
  for task,row in json.loads(p.read_text()).get('tasks',{}).items():
   if isinstance(row,dict) and row.get('status')=='published':images[task]=row['image']
 helper=load_helper();cells=[]
 full=json.loads((ROOT/'artifacts/v82_full89_launch_20261009.json').read_text())
 for i,md in enumerate(sorted(ORIGINAL.glob('*/task.md'))):
  task=md.parent.name;parts=md.read_text().split('---',2);front=yaml.safe_load(parts[1]);instruction=parts[2].strip()
  target=TASKS/task;target.mkdir();helper.prepare_build_context(md.parent/'environment',target/'environment')
  shutil.copytree(md.parent/'verifier',target/'tests')
  skill_paths=sorted((target/'environment/skills').glob('*/SKILL.md'))
  if skill_paths:
   instruction+='\n\nAvailable general skills are installed under /skills. Read relevant SKILL.md files before using them:\n'+'\n'.join('/skills/'+p.parent.name+'/SKILL.md' for p in skill_paths)
  (target/'instruction.md').write_text(instruction+'\n')
  env=dict(front.get('environment') or {});env={k:v for k,v in env.items() if k in ['build_timeout_sec','cpus','memory_mb','storage_mb','gpus','workdir','network_mode']}
  env.setdefault('build_timeout_sec',600);env['docker_image']=images.get(task,f'skillsbench-local/{task}:v1.1')
  taskcfg=dict(schema_version='1.1',agent=dict(timeout_sec=float((front.get('agent') or {}).get('timeout_sec',1800))),verifier=dict(timeout_sec=float((front.get('verifier') or {}).get('timeout_sec',1800))),environment=env)
  TaskConfig.model_validate(taskcfg);(target/'task.toml').write_text(toml.dumps(taskcfg))
  host=[145,152][i%2];original=next(c for c in full['cells'] if c['host']==host and c['arm']=='memory_mh')
  cfg=json.loads(Path(original['config']).read_text());name=f'skillsbench-v83-memory-mh-{task}-remote{host}-20261011'
  cfg.update(job_name=name,n_concurrent_trials=1,environment_build_timeout_multiplier=10.0,timeout_multiplier=1.0)
  cfg['datasets'][0].update(path=str(TASKS),task_names=[task])
  agent=cfg['agents'][0];agent.update(concurrency_group=name,override_timeout_sec=None)
  k=agent['kwargs'];k.update(sampling_budget_sec=taskcfg['agent']['timeout_sec'],sampling_boundary_reserve_sec=min(180,taskcfg['agent']['timeout_sec']*.1),total_token_limit=1000000000,meaningful_action_limit=1000000,experience_index_path=str(SOURCE/'compiled_skillsbench_experience.json'))
  k['llm_kwargs']['max_tokens']=65536
  cfg['environment']['import_path']='power_agent.skillsbench_environment:SkillsBenchEnvironment';cfg['environment']['kwargs']['pull_stall_timeout_sec']=1800
  JobConfig.model_validate(cfg);p=ROOT/'artifacts'/f'{name}.json';p.write_text(json.dumps(cfg,indent=2)+'\n')
  cells.append(dict(task=task,host=host,slots=1,config=str(p),job=str(ROOT/'jobs'/name),log=str(ROOT/'logs'/f'{name}.log'),agent_timeout_sec=taskcfg['agent']['timeout_sec'],verifier_timeout_sec=taskcfg['verifier']['timeout_sec'],build_timeout_sec=env['build_timeout_sec'],image_source='historical_published' if task in images else 'original_dockerfile',status='prepared',pid=None))
 assert len(cells)==87
 m=dict(created_at=datetime.now(timezone.utc).isoformat(),status='prepared',source_snapshot=str(SOURCE),task_root=str(TASKS),cells=cells,total_trials=len(cells),method='Frozen v82 memory_mh; SkillsBench original skills exposed at /skills; historical per-response 65536; official per-task timeouts; no step cap; no whole-task token cap.',history_manifest=str(HISTORY),concurrency_per_host=4,base_rerun=False,compiler_status='pending')
 save(m);return m

async def compile_experience():
 import scripts.compile_training_experiences as compiler
 from types import SimpleNamespace
 compiler.TASKS=TASKS;compiler.OUTPUT=SOURCE/'compiled_skillsbench_experience.json'
 await compiler.compile_all(SimpleNamespace(hosts=[145,152],concurrency_per_host=1,retry_empty=False))
 data=json.loads(compiler.OUTPUT.read_text());complete={r['task']:r for r in data['records']}
 # Empty extraction is explicitly valid; failed offline JSON does not omit a task.
 for md in TASKS.glob('*/instruction.md'):
  if md.parent.name not in complete:
   complete[md.parent.name]=dict(task=md.parent.name,instruction=md.read_text(),guide='',references=[],grounded_lessons=[],transfer_confidence='low',compiler_incomplete=True)
 compiler.save(complete)


def schedule():
 from scripts.shared_endpoint_actor_reservations import acquire,adopt,adopt_existing,release
 m=json.loads(MANIFEST.read_text())
 if m['compiler_status']!='finished':
  asyncio.run(compile_experience());m.update(compiler_status='finished');save(m)
 while True:
  tb=json.loads((ROOT/'artifacts/v83_long_reply_launch_20261011.json').read_text())
  for c in m['cells']:
   if c['status']=='running' and not alive(c['pid']):
    c['status']='finished' if list(Path(c['job']).glob('*/result.json')) else 'stopped_incomplete'
    if c.get('endpoint_reservation_token'):release(c['endpoint_reservation_token'],'skills_runner_terminal')
   if c['status']=='running' and alive(c['pid']):
    cfg=json.loads(Path(c['config']).read_text())
    claim=adopt_existing(cfg['agents'][0]['kwargs']['api_base'],agent_slots(c),c['job'],'skills',c['pid'],{'manifest':str(MANIFEST),'config':c['config']})
    c['endpoint_reservation_token']=claim['token']
   if c['status']=='finished' and repair_environment_start(c):
    save(m);print(json.dumps(dict(event='environment_timeout_refill',task=c['task'],host=c['host'])),flush=True)
   active=sum(agent_slots(x) for x in tb['cells']+m['cells'] if x['host']==c['host'] and alive(x.get('pid')))
   if c['status']!='prepared' or active>=4:continue
   assert not Path(c['job']).exists()
   cfg=json.loads(Path(c['config']).read_text())
   claim=acquire(cfg['agents'][0]['kwargs']['api_base'],agent_slots(c),c['job'],'skills')
   if claim is None:continue
   try:
    with Path(c['log']).open('ab') as out:
     p=subprocess.Popen(['bash',str(RUNNER),'--config-plan',c['config'],'--run'],cwd=ROOT,env=dict(os.environ,V78_SOURCE_SNAPSHOT=c.get('source_snapshot',str(SOURCE))),stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
    adopt(claim['token'],p.pid)
   except BaseException:
    release(claim['token'],'skills_launch_failed');raise
   c.update(status='running',pid=p.pid,endpoint_reservation_token=claim['token']);save(m);print(json.dumps(dict(task=c['task'],host=c['host'],pid=p.pid)),flush=True)
  done=all(c['status'] in ['finished','stopped_incomplete'] for c in m['cells']);m.update(status='finished' if done else 'queued_or_running');save(m)
  if done:return
  time.sleep(30)
if __name__=='__main__':
 if '--schedule' in sys.argv:schedule()
 else:
  m=prepare()
  if not alive(m.get('scheduler_pid'),b'scripts.run_v83_skillsbench'):
   with (ROOT/'logs/v83_skillsbench_scheduler_20261011.log').open('ab') as out:
    p=subprocess.Popen([sys.executable,'-m','scripts.run_v83_skillsbench','--schedule'],cwd=ROOT,stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
   m.update(scheduler_pid=p.pid,status='compiling_experience_then_queued');save(m)
  print(json.dumps(dict(manifest=str(MANIFEST),tasks=m['total_trials'],scheduler_pid=m['scheduler_pid'])))
