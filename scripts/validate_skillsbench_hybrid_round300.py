"""SkillsBench87, frozen Qwen3.5 native versus thought recovery presence0.5."""
import argparse,asyncio,importlib.util,json,os,shutil,subprocess,sys,time
from collections import Counter
from pathlib import Path
from datetime import datetime,timezone
ROOT=Path('/cpfs01/pnx/power_agent');ART=ROOT/'artifacts';TAG='skillsbench_hybrid_round300_20261018'
SOURCE=ART/('source_'+TAG);DEST=ART/TAG;MANIFEST=ART/('manifest_'+TAG+'.json');TASKS=ART/'v83_skillsbench_tasks_20261011'
PYTHON='/cpfs01/pnx/miniconda3/envs/tb2.1/bin/python';HOSTS=[f'http://109.22.128.{n}:18600/v1' for n in [162,148,147,157,161,144,150]]+['http://127.0.0.1:18610/v1'];ARMS=['native_stats','hybrid_thought05']
sys.path[:0]=[str(ROOT),'/cpfs01/pnx/terminal-bench-2-1']
from scripts.validate_hybrid_full_round299 import now,read,write,live_processes

def prepare():
 assert not MANIFEST.exists(),'Preserve registered experiment'
 old=read(ART/'v83_skillsbench_launch_20261011.json');native=read(ART/'tb21_full80k_manifest_qwen35_round90_20261014.json');hybrid=read(ART/'tb21_manifest_hybrid_full_round299_20261018.json')
 base=next(r for r in native['rows'] if r['arm']=='base80k');hy=next(r for r in hybrid['rows'] if r['arm']=='hybrid_thought05')
 origins={};DEST.mkdir(exist_ok=True)
 for arm,origin in [('native_stats',native['source_snapshot']),('hybrid_thought05',hybrid['source_snapshot'])]:
  target=SOURCE/'origins'/arm;shutil.copytree(origin,target,ignore=shutil.ignore_patterns('__pycache__'));origins[arm]=target
  # Environment repairs are shared; leave both actor policy trees intact.
  support=Path(hybrid['source_snapshot'])
  for p in (support/'power_agent').glob('*.py'):
   if not (target/'power_agent'/p.name).exists():shutil.copyfile(p,target/'power_agent'/p.name)
  for p in (support/'scripts').glob('*.py'):
   if not (target/'scripts'/p.name).exists():shutil.copyfile(p,target/'scripts'/p.name)
  for p in (ROOT/'power_agent').glob('skillsbench*environment.py'):shutil.copyfile(p,target/'power_agent'/p.name)
  shutil.copyfile(ROOT/'scripts/skillsbench_hybrid_environment_round300.py',target/'scripts/skillsbench_hybrid_environment_round300.py')
  shutil.copyfile(support/'scripts/shared_endpoint_actor_reservations.py',target/'scripts/shared_endpoint_actor_reservations.py')
  driver=(support/'scripts/tb21_two_machine_round68.py').read_text()
  needle="            if cleaned:\n                release(claim['token'], 'original_task_terminal_and_cleaned')"
  assert needle in driver
  driver=driver.replace(needle,"            outcome.update(phase='terminal', finished_at=stamp(), seconds=time.monotonic()-started)\n            write(directory / 'outcome.json', outcome)\n"+needle)
  (target/'scripts/skills_driver_round300.py').write_text(driver)
 rows=[]
 from harbor.models.trial.config import TrialConfig
 from harbor.models.task.task import Task
 for i,cell in enumerate(sorted(old['cells'],key=lambda r:r['task'])):
  task=cell['task'];historical=read(cell['config']);tc=Task(TASKS/task).config;endpoint=HOSTS[i%8]
  for arm in ARMS:
   source=origins[arm];c=read((base if arm=='native_stats' else hy)['configuration']);name=f'skills-{arm}-{task}-{TAG}'
   c.update(trial_name=name,trials_dir=str(ART/('trials_'+TAG)),task=dict(path=str(TASKS/task)),environment_build_timeout_multiplier=10.,timeout_multiplier=1.)
   c['agent']['concurrency_group']=name;c['agent']['override_timeout_sec']=None
   kw=c['agent']['kwargs'];kw.update(api_base=endpoint,sampling_budget_sec=float(tc.agent.timeout_sec),sampling_boundary_reserve_sec=min(180.,float(tc.agent.timeout_sec)*.1),repair_index_path=str(source/'repair_memory.json'),experience_index_path=str(source/'compiled_training_experience.json'))
   kw['llm_kwargs']['max_tokens']=65536
   c['environment']=json.loads(json.dumps(historical['environment']));kind=c['environment']['import_path'].split(':')[1]
   c['environment']['import_path']='scripts.skillsbench_hybrid_environment_round300:Audited'+kind
   c['environment']['kwargs']['manual_release']=False
   TrialConfig.model_validate(c);path=ART/('configs_'+TAG)/(name+'.json');write(path,c)
   public=source/'task_public_inputs'/task;public.mkdir(exist_ok=True,parents=True)
   for fn in ['instruction.md','task.toml']:shutil.copyfile(TASKS/task/fn,public/fn)
   rows.append(dict(name=name,arm=arm,task=task,endpoint=endpoint,seed=kw['sampling_seed'],pool='skillsbench87',configuration=str(path),outcome=str(Path(c['trials_dir'])/name/'outcome.json'),policy_source=str(source)))
 assert len(rows)==174 and len({r['task'] for r in rows})==87
 write(MANIFEST,dict(at=now(),rows=rows,arms=ARMS,tasks=sorted({r['task'] for r in rows}),planned=174,model='Qwen3.5-35B-A3B',reply_cap=65536,original_task_timeouts=True,skills_mode='original supplied skills at /skills, identical both arms',cap_per_endpoint=8,shared_with_terminalbench=True,native_policy_source=native['source_snapshot'],hybrid_policy_source=hybrid['source_snapshot'],new_native_controls=87,historical_qwen36_scores_reused=False))
 print('Registered174 fresh trials',flush=True)
async def trial(name):
 row=next(r for r in read(MANIFEST)['rows'] if r['name']==name);source=Path(row['policy_source']);sys.path[:0]=[str(source),str(ROOT),'/cpfs01/pnx/terminal-bench-2-1']
 try:
  from power_agent.publication_trace_round186 import install_final_only_publication_dump
  install_final_only_publication_dump()
 except ModuleNotFoundError:pass
 spec=importlib.util.spec_from_file_location('skills_driver_round300',source/'scripts/skills_driver_round300.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);mod.SOURCE=source;mod.MANIFEST=MANIFEST;mod.TASKS=TASKS
 await mod.trial(name)
def analyze():
 from scripts import validate_two_sampling_methods_round285 as helper
 rows=[dict(r,**helper.outcome_summary(r['outcome']),seconds=helper.elapsed_seconds(r['outcome'])) for r in read(MANIFEST)['rows']]
 # SkillsBench can publish CTRF plus reward without a test-stdout file.
 for r in rows:
  if r['phase']!='terminal' or r['valid'] or r.get('exception') is not None:continue
  directory=Path(r['outcome']).parent;ctrf=directory/'verifier/ctrf.json';reward=directory/'verifier/reward.txt'
  if not ctrf.exists() or not reward.exists():continue
  o=read(r['outcome']);report=read(ctrf)
  if o.get('original_official_verifier') and o.get('actual_resources_verified') and o.get('cleanup_complete') and isinstance(o.get('raw_reward'),(int,float)) and 0<=o['raw_reward']<=1 and float(reward.read_text().strip())==o['raw_reward'] and isinstance(report.get('results',{}).get('summary'),dict):
   r.update(valid=True,verifier_evidence='Original SkillsBench CTRF and reward.txt; stdout is not required by this verifier')
 right={r['task']:r for r in rows if r['arm']=='native_stats' and r['valid']};arms={}
 for arm in ARMS:
  selected=[r for r in rows if r['arm']==arm];pairs=[(r,right[r['task']]) for r in selected if r['valid'] and r['task'] in right]
  arms[arm]=dict(planned=87,terminal=sum(r['phase']=='terminal' for r in selected),valid=sum(r['valid'] for r in selected),successes=sum(r['valid'] and r['reward']==1 for r in selected),partial_scores=sum(r['valid'] and 0<r['reward']<1 for r in selected),paired=dict(pairs=len(pairs),candidate_successes=sum(a['reward']==1 for a,b in pairs),native_successes=sum(b['reward']==1 for a,b in pairs),wins=sum(a['reward']>b['reward'] for a,b in pairs),losses=sum(a['reward']<b['reward'] for a,b in pairs)))
  valid=[r for r in selected if r['valid']]
  arms[arm].update(score_sum=sum(r['reward'] for r in valid),mean_score=sum(r['reward'] for r in valid)/len(valid) if valid else None)
  arms[arm]['paired'].update(candidate_score_sum=sum(a['reward'] for a,b in pairs),native_score_sum=sum(b['reward'] for a,b in pairs),candidate_mean_score=sum(a['reward'] for a,b in pairs)/len(pairs) if pairs else None,native_mean_score=sum(b['reward'] for a,b in pairs)/len(pairs) if pairs else None,candidate_partial_scores=sum(0<a['reward']<1 for a,b in pairs),native_partial_scores=sum(0<b['reward']<1 for a,b in pairs))
  if arm!='native_stats':arms[arm]['costs']=helper.cost_comparison(rows,arm,'native_stats')
 d=dict(at=now(),planned=174,terminal=sum(r['phase']=='terminal' for r in rows),arms=arms,records=rows);write(ART/('analysis_'+TAG+'.json'),d);return d

def schedule():
 from scripts.validate_two_sampling_methods_round285 import server_info
 from scripts.shared_endpoint_actor_reservations import REGISTRY
 info=[server_info(e) for e in HOSTS];write(DEST/'endpoints.json',info);assert all(x['compatible'] for x in info)
 m=read(MANIFEST);pending=list(m['rows']);children={};analysis_child=None;last_analysis=0
 while True:
  # One refill for the observed pre-generation SkillsBench index adapter error.
  for r in m['rows']:
   outcome=Path(r['outcome'])
   if r.get('index_adapter_refill') or not outcome.exists():continue
   o=read(outcome)
   if o.get('phase')!='terminal':continue
   e=o.get('original_exception') or {};usage=o.get('physical_RPC') or {}
   if e.get('exception_type')!='KeyError' or '_experience_context.records' not in e.get('exception_traceback','') or usage.get('requests')!=0:continue
   previous=dict(r);name=r['name']+'-index-adapter-refill1';c=read(r['configuration']);c['trial_name']=name;c['agent']['concurrency_group']=name
   path=ART/('configs_'+TAG)/(name+'.json');write(path,c)
   r.update(name=name,configuration=str(path),outcome=str(Path(c['trials_dir'])/name/'outcome.json'),index_adapter_refill=True,previous_infrastructure_attempts=[previous])
   if not any(x is r for x in pending):pending.append(r)
   write(MANIFEST,m)
   print('Pre-generation index adapter refill:',name,flush=True)
  procs=live_processes();running_names={args[args.index('--trial')+1] for args in procs.values()}
  tb=read(ART/'tb21_manifest_hybrid_full_round299_20261018.json')['rows'];allrows=tb+m['rows'];occupied=Counter(r['endpoint'] for r in allrows if r['name'] in running_names)
  # Other experiments share the same reservation cap; count their live claims too.
  known={r['name'] for r in allrows}
  registry=read(REGISTRY)
  for claim in registry['reservations']:
   if claim['job'] not in known and Path('/proc',str(claim['owner_pid'])).exists():occupied[claim['api_base']]+=claim['slots']
  for r in list(pending):
   if r['name'] in running_names or Path(r['outcome']).exists():pending.remove(r);continue
   if occupied[r['endpoint']]>=8:continue
   assert not Path(r['outcome']).parent.exists()
   with (DEST/(r['name']+'.log')).open('ab') as f:p=subprocess.Popen([PYTHON,str(ROOT/'scripts'/Path(__file__).name),'--trial',r['name']],cwd=ROOT,stdin=subprocess.DEVNULL,stdout=f,stderr=f,start_new_session=True)
   children[r['name']]=p;pending.remove(r);occupied[r['endpoint']]+=1
  write(DEST/'queue.json',dict(at=now(),pid=os.getpid(),pending=len(pending),live_workers_by_endpoint=dict(occupied),children=[dict(name=n,pid=p.pid,exit_code=p.poll()) for n,p in children.items()]))
  if time.monotonic()-last_analysis>=60 and (analysis_child is None or analysis_child.poll() is not None):
   with (DEST/'analysis.log').open('ab') as f:analysis_child=subprocess.Popen([PYTHON,str(ROOT/'scripts'/Path(__file__).name),'--analyze'],cwd=ROOT,stdin=subprocess.DEVNULL,stdout=f,stderr=f,start_new_session=True)
   last_analysis=time.monotonic()
  if not pending and all(p.poll() is not None for p in children.values()) and not any(r['name'] in running_names for r in m['rows']):
   analyze();write(DEST/'terminal.json',dict(at=now(),exit_codes={n:p.returncode for n,p in children.items()}));break
  time.sleep(10)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--schedule',action='store_true');p.add_argument('--analyze',action='store_true');p.add_argument('--trial');a=p.parse_args()
 if a.prepare:prepare()
 elif a.schedule:schedule()
 elif a.trial:asyncio.run(trial(a.trial))
 elif a.analyze:
  d=analyze();print(d['at'],d['terminal'],d['planned'])
