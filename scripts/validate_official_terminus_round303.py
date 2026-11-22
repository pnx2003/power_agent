"""Unmodified installed Harbor Terminus2, Qwen3.5, TB2.1 89 + SkillsBench87."""
import argparse,asyncio,json,os,shutil,subprocess,sys,time,importlib.metadata
from collections import Counter
from pathlib import Path
ROOT=Path('/cpfs01/pnx/power_agent');ART=ROOT/'artifacts';TAG='official_terminus_round303_20261018';SOURCE=ART/('source_'+TAG);DEST=ART/TAG;MANIFEST=ART/('manifest_'+TAG+'.json')
PYTHON='/cpfs01/pnx/miniconda3/envs/tb2.1/bin/python';HOSTS=[f'http://109.22.128.{n}:18600/v1' for n in [162,148,147,157,161,144,150]]+['http://127.0.0.1:18610/v1']
sys.path[:0]=[str(ROOT),'/cpfs01/pnx/terminal-bench-2-1']
from scripts.validate_hybrid_full_round299 import now,read,write,live_processes
OFFICIAL='harbor.agents.terminus_2.terminus_2:Terminus2'
def prepare():
 assert not MANIFEST.exists(),'Preserve registered official controls'
 tb=read(ART/'tb21_manifest_hybrid_full_round299_20261018.json');skills=read(ART/'manifest_skillsbench_hybrid_round300_20261018.json')
 shutil.copytree(tb['source_snapshot'],SOURCE,ignore=shutil.ignore_patterns('__pycache__'));DEST.mkdir(exist_ok=True)
 shutil.copyfile(ROOT/'scripts/skillsbench_hybrid_environment_round300.py',SOURCE/'scripts/skillsbench_hybrid_environment_round300.py')
 for p in (ROOT/'power_agent').glob('skillsbench*environment.py'):shutil.copyfile(p,SOURCE/'power_agent'/p.name)
 from harbor.models.trial.config import TrialConfig
 from harbor.agents.terminus_2.terminus_2 import Terminus2
 import inspect
 official_file=Path(inspect.getfile(Terminus2));shutil.copytree(official_file.parent,SOURCE/'official_terminus2_reference',ignore=shutil.ignore_patterns('__pycache__'))
 rows=[]
 for i in range(89):
  for benchmark,templates in [('tb21',tb['rows']),('skillsbench',skills['rows'])]:
   tasks=sorted({r['task'] for r in templates})
   if i>=len(tasks):continue
   task=tasks[i];previous=next(r for r in templates if r['task']==task);c=read(previous['configuration']);endpoint=HOSTS[(i*2+(benchmark=='skillsbench'))%8];cap=80000 if benchmark=='tb21' else 65536
   name=f'official-terminus-{benchmark}-{task}-{TAG}'
   c.update(trial_name=name,trials_dir=str(ART/('trials_'+TAG)))
   c['agent']=dict(name='terminus-2',import_path=OFFICIAL,model_name='openai/Qwen/Qwen3.5-35B-A3B',concurrency_group=name,kwargs=dict(api_base=endpoint,model_info=dict(max_input_tokens=262144,max_output_tokens=cap,input_cost_per_token=0.,output_cost_per_token=0.),llm_kwargs=dict(max_tokens=cap)))
   TrialConfig.model_validate(c);path=ART/('configs_'+TAG)/(name+'.json');write(path,c)
   rows.append(dict(name=name,benchmark=benchmark,task=task,arm='official_terminus2',endpoint=endpoint,configuration=str(path),outcome=str(Path(c['trials_dir'])/name/'outcome.json'),task_root=c['task']['path'],reply_cap=cap))
 assert len(rows)==176
 write(MANIFEST,dict(at=now(),tag=TAG,rows=rows,planned=176,benchmarks=dict(tb21=89,skillsbench=87),agent_import_path=OFFICIAL,installed_agent_file=str(official_file),installed_agent_version='2.0.0',harbor_version=importlib.metadata.version('harbor'),agent_modified=False,agent_subclassed=False,monkeypatches=False,official_summarization_default=True,official_prompts_default=True,temperature_override=None,top_p_override=None,source_snapshot=str(SOURCE),shared_actor_cap=8,model='Qwen3.5-35B-A3B',original_task_timeouts=True,skills_available_in_both_existing_and_official_skillsbench=True,original_round90_unchanged=True,usage_scope='Official Harbor agent usage, not independently audited native physical-RPC totals.',provider_usd_unavailable=True))
 print('Registered176 official Terminus2 trials:89 TB2.1 +87 SkillsBench',flush=True)
async def trial(name):
 os.environ['LITELLM_LOCAL_MODEL_COST_MAP']='True';os.environ['OPENAI_API_KEY']='local-no-auth'
 for k in ['http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','all_proxy']:os.environ.pop(k,None)
 sys.path[:0]=[str(SOURCE),str(ROOT),'/cpfs01/pnx/terminal-bench-2-1']
 from dotenv import load_dotenv
 load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env')
 from harbor.models.trial.config import TrialConfig
 from harbor.trial.trial import Trial
 from harbor.agents.terminus_2.terminus_2 import Terminus2
 from scripts.shared_endpoint_actor_reservations import acquire,release
 row=next(r for r in read(MANIFEST)['rows'] if r['name']==name);config=TrialConfig.model_validate_json(Path(row['configuration']).read_text());D=Path(row['outcome']).parent
 assert not D.exists(),'Never overwrite attempted official trial'
 claim=None
 while claim is None:
  claim=acquire(row['endpoint'],1,name,'official-terminus303')
  if claim is None:await asyncio.sleep(5)
 started=time.monotonic();out=dict(name=name,task=row['task'],benchmark=row['benchmark'],arm=row['arm'],phase='admitted',started_at=now(),agent_import_path=OFFICIAL,agent_modified=False);native=None
 try:
  native=await Trial.create(config);assert type(native.agent) is Terminus2,'Official agent must not be subclassed'
  write(row['outcome'],out);await native.run()
 except BaseException as error:out['driver_exception']=dict(type=type(error).__name__,message=str(error)[:1500])
 finally:
  if native is not None:
   result=native.result;actor=result.agent_result;reward=(result.verifier_result.rewards or {}).get('reward') if result.verifier_result else None
   log=(D/'trial.log').read_text(errors='replace') if (D/'trial.log').exists() else '';resources=[json.loads(l) for l in (D/'resource-readback.jsonl').open()] if (D/'resource-readback.jsonl').exists() else []
   # Official Terminus has one main container and no custom branch containers.
   resource_ok=bool(resources) and all(r['passed'] for r in resources)
   ctrf=D/'verifier/ctrf.json';stdout=D/'verifier/test-stdout.txt';reward_file=D/'verifier/reward.txt'
   evidence=reward_file.exists() and (ctrf.exists() or stdout.exists() or (D/'verifier/test_output.log').exists())
   exception=result.exception_info.model_dump(mode='json') if result.exception_info else None;cleaned='[agentbay] session deleted' in log
   valid=isinstance(reward,(int,float)) and 0<=reward<=1 and resource_ok and cleaned and evidence and (exception is None or exception.get('exception_type')=='AgentTimeoutError')
   usage=dict(input_tokens=actor.n_input_tokens,output_tokens=actor.n_output_tokens,cache_tokens=actor.n_cache_tokens) if actor else None
   out.update(reward=reward,valid=valid,actual_resources_verified=resource_ok,actual_resource_records=resources,cleanup_complete=cleaned,verifier_evidence=bool(evidence),exception=exception,usage=usage,provider_USD=None,official_agent_context=actor.model_dump(mode='json') if actor else None)
  else:out.update(reward=None,valid=False,cleanup_complete=False)
  out.update(phase='terminal',finished_at=now(),seconds=time.monotonic()-started);write(row['outcome'],out)
  release(claim['token'],'official trial terminal')
def analyze():
 m=read(MANIFEST);rows=[]
 for r in m['rows']:
  p=Path(r['outcome']);o=read(p) if p.exists() else dict(phase='pending',valid=False,reward=None)
  rows.append(dict(r,**{k:o.get(k) for k in ['phase','valid','reward','exception','usage','seconds']}))
 arms={}
 for benchmark in ['tb21','skillsbench']:
  selected=[r for r in rows if r['benchmark']==benchmark];valid=[r for r in selected if r['valid']];usable=[r for r in selected if r.get('usage') and r['usage'].get('input_tokens') is not None and r['usage'].get('output_tokens') is not None]
  arms[benchmark]=dict(planned=len(selected),terminal=sum(r['phase']=='terminal' for r in selected),valid=len(valid),successes=sum(r['reward']==1 for r in valid),partial_scores=sum(0<r['reward']<1 for r in valid),score_sum=sum(r['reward'] for r in valid),mean_score=sum(r['reward'] for r in valid)/len(valid) if valid else None,usage=dict(records=len(usable),input_tokens=sum(r['usage']['input_tokens'] for r in usable),output_tokens=sum(r['usage']['output_tokens'] for r in usable),cache_tokens=sum(r['usage'].get('cache_tokens') or 0 for r in usable)))
  ref_file=ART/('tb21_analysis_hybrid_missing_refill_round302_20261018.json' if benchmark=='tb21' else 'analysis_skillsbench_hybrid_round300_20261018.json');reference=read(ref_file)['records'];comparisons={}
  if benchmark=='tb21':reference += [r for r in read(ART/'tb21_analysis_qwen35_missing_scores_refill_round289_20261018.json')['records'] if r['arm']=='native_stats']
  for arm in ['native_stats','hybrid_thought05']:
   right={r['task']:r for r in reference if r['arm']==arm and r['valid']};pairs=[(r,right[r['task']]) for r in valid if r['task'] in right]
   comparisons[arm]=dict(pairs=len(pairs),official_full_passes=sum(a['reward']==1 for a,b in pairs),reference_full_passes=sum(b['reward']==1 for a,b in pairs),official_mean_score=sum(a['reward'] for a,b in pairs)/len(pairs) if pairs else None,reference_mean_score=sum(b['reward'] for a,b in pairs)/len(pairs) if pairs else None)
  arms[benchmark]['comparisons']=comparisons
 d=dict(at=now(),planned=176,terminal=sum(r['phase']=='terminal' for r in rows),benchmarks=arms,records=rows,original_round90_unchanged=True,agent_modified=False);write(ART/('analysis_'+TAG+'.json'),d);return d

def schedule():
 from scripts.validate_two_sampling_methods_round285 import server_info
 from scripts.shared_endpoint_actor_reservations import REGISTRY
 info=[server_info(e) for e in HOSTS];write(DEST/'endpoints.json',info);assert all(x['compatible'] for x in info)
 m=read(MANIFEST);pending=list(m['rows']);children={};last_analysis=0;analysis_child=None
 while True:
  procs=live_processes();running_names={args[args.index('--trial')+1] for args in procs.values()};registry=read(REGISTRY)
  occupied=Counter();claimed=set()
  for c in registry['reservations']:
   if c['owner_pid'] in procs:
    occupied[c['api_base']]+=c['slots'];claimed.add(c['owner_pid'])
  known={r['name']:r for r in m['rows']}
  for pid,args in procs.items():
   name=args[args.index('--trial')+1]
   if pid not in claimed and name in known:occupied[known[name]['endpoint']]+=1
  for r in list(pending):
   if r['name'] in running_names or Path(r['outcome']).exists():pending.remove(r);continue
   if occupied[r['endpoint']]>=8:continue
   with (DEST/(r['name']+'.log')).open('ab') as f:p=subprocess.Popen([PYTHON,str(SOURCE/'scripts'/Path(__file__).name),'--trial',r['name']],cwd=SOURCE,stdin=subprocess.DEVNULL,stdout=f,stderr=f,start_new_session=True)
   children[r['name']]=p;pending.remove(r);occupied[r['endpoint']]+=1
  write(DEST/'queue.json',dict(at=now(),pid=os.getpid(),pending=len(pending),live_workers_by_endpoint=dict(occupied),children=[dict(name=n,pid=p.pid,exit_code=p.poll()) for n,p in children.items()]))
  if time.monotonic()-last_analysis>=60 and (analysis_child is None or analysis_child.poll() is not None):
   with (DEST/'analysis.log').open('ab') as f:analysis_child=subprocess.Popen([PYTHON,str(SOURCE/'scripts'/Path(__file__).name),'--analyze'],cwd=SOURCE,stdin=subprocess.DEVNULL,stdout=f,stderr=f,start_new_session=True)
   last_analysis=time.monotonic()
  if not pending and all(p.poll() is not None for p in children.values()):
   analyze();write(DEST/'terminal.json',dict(at=now(),exit_codes={n:p.returncode for n,p in children.items()}));break
  time.sleep(10)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--schedule',action='store_true');p.add_argument('--trial');p.add_argument('--analyze',action='store_true');a=p.parse_args()
 if a.prepare:prepare()
 elif a.schedule:schedule()
 elif a.trial:asyncio.run(trial(a.trial))
 elif a.analyze:
  d=analyze();print(d['at'],d['terminal'],d['planned'])
