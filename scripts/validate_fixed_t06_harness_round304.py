"""Queued fixed-T0.6 harness comparison: official Terminus2 vs Power Agent."""
import argparse,asyncio,importlib.util,json,os,shutil,sys,time
from pathlib import Path
ROOT=Path('/cpfs01/pnx/power_agent');ART=ROOT/'artifacts';TAG='fixed_t06_harness_round304_20261018';SOURCE=ART/('source_'+TAG);DEST=ART/TAG;MANIFEST=ART/('manifest_'+TAG+'.json')
sys.path[:0]=[str(ROOT),'/cpfs01/pnx/terminal-bench-2-1']
from scripts.validate_hybrid_full_round299 import now,read,write
ARMS=['official_terminus_t06','power_terminus_t06']
def prepare():
 assert not MANIFEST.exists(),'Preserve registered experiment'
 official=read(ART/'manifest_official_terminus_round303_20261018.json');skills=read(ART/'manifest_skillsbench_hybrid_round300_20261018.json');tb=read(ART/'tb21_manifest_hybrid_full_round299_20261018.json')
 shutil.copytree(official['source_snapshot'],SOURCE,ignore=shutil.ignore_patterns('__pycache__'));DEST.mkdir(exist_ok=True)
 power_source=SOURCE/'origins/power';old_power=next(r for r in skills['rows'] if r['arm']=='hybrid_thought05')['policy_source'];shutil.copytree(old_power,power_source,ignore=shutil.ignore_patterns('__pycache__'))
 # Shared frozen environment adapters, distinct unchanged agent implementations.
 for p in (SOURCE/'power_agent').glob('skillsbench*environment.py'):shutil.copyfile(p,power_source/'power_agent'/p.name)
 shutil.copyfile(SOURCE/'scripts/skillsbench_hybrid_environment_round300.py',power_source/'scripts/skillsbench_hybrid_environment_round300.py')
 driver=(SOURCE/'scripts/tb21_two_machine_round68.py').read_text();needle="            if cleaned:\n                release(claim['token'], 'original_task_terminal_and_cleaned')"
 assert needle in driver;driver=driver.replace(needle,"            outcome.update(phase='terminal', finished_at=stamp(), seconds=time.monotonic()-started)\n            write(directory / 'outcome.json', outcome)\n"+needle);(power_source/'scripts/fixed_t06_driver_round304.py').write_text(driver)
 from harbor.models.trial.config import TrialConfig
 rows=[]
 for previous in official['rows']:
  benchmark=previous['benchmark'];task=previous['task'];cap=previous['reply_cap']
  for arm in ARMS:
   c=read(previous['configuration']);name=f'{arm}-{benchmark}-{task}-{TAG}';c.update(trial_name=name,trials_dir=str(ART/('trials_'+TAG)))
   if arm=='official_terminus_t06':
    kw=c['agent']['kwargs'];kw['temperature']=.6;kw['llm_kwargs']=dict(max_tokens=cap,timeout=1200,top_p=.95,presence_penalty=0.,extra_body=dict(top_k=20,min_p=0.,repetition_penalty=1.))
    source=SOURCE
   else:
    templates=tb['rows'] if benchmark=='tb21' else skills['rows'];template=next(r for r in templates if r['task']==task and r['arm']=='hybrid_thought05');c['agent']=read(template['configuration'])['agent'];c['agent']['name']='fixed-code-recipe-t06';c['agent']['import_path']='power_agent.code_recipe_sampling_round157:CodeRecipeAgent'
    source=power_source;kw=c['agent']['kwargs'];kw.update(experiment_arm='code_recipe',api_base=previous['endpoint'],repair_index_path=str(source/'repair_memory.json'),experience_index_path=str(source/'compiled_training_experience.json'));kw['llm_kwargs'].update(max_tokens=cap,request_timeout_sec=1200.)
    public=source/'task_public_inputs'/task;public.mkdir(exist_ok=True,parents=True)
    for fn in ['instruction.md','task.toml']:shutil.copyfile(Path(c['task']['path'])/fn,public/fn)
   c['agent']['concurrency_group']=name
   TrialConfig.model_validate(c);path=ART/('configs_'+TAG)/(name+'.json');write(path,c)
   rows.append(dict(name=name,benchmark=benchmark,task=task,arm=arm,endpoint=previous['endpoint'],configuration=str(path),outcome=str(Path(c['trials_dir'])/name/'outcome.json'),task_root=c['task']['path'],reply_cap=cap,policy_source=str(source),seed=kw.get('sampling_seed'),pool='fixed-t06-harness'))
 assert len(rows)==352
 shutil.copyfile(ROOT/'scripts/validate_official_terminus_round303.py',SOURCE/'scripts/validate_official_terminus_round303.py');shutil.copyfile(__file__,SOURCE/'scripts'/Path(__file__).name)
 write(MANIFEST,dict(at=now(),tag=TAG,rows=rows,planned=352,arms=ARMS,benchmarks=dict(tb21=89,skillsbench=87),model='Qwen3.5-35B-A3B',temperature=.6,top_p=.95,top_k=20,presence_penalty=0.,dynamic_temperature_switching=False,error_recovery_switching=False,thinking_length_switching=False,source_snapshot=str(SOURCE),shared_actor_cap=8,same_task_endpoint_for_both_arms=True,request_timeout_seconds=1200,original_task_timeouts=True,reply_caps=dict(tb21=80000,skillsbench=65536),wait_for_prior_admission_queue='official_terminus_round303_20261018',scope='Fixed sampling comparison of unchanged official Terminus2 versus existing Power Agent framework CodeRecipeAgent. Fresh controls; original results unchanged. No dynamic long-thought/error-recovery policy in either arm.'))
 print('Registered352 fixed-T0.6 harness trials; queued after original official admission',flush=True)
def official_driver():
 spec=importlib.util.spec_from_file_location('official_driver304',ROOT/'scripts/validate_official_terminus_round303.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
 m.TAG=TAG;m.SOURCE=SOURCE;m.DEST=DEST;m.MANIFEST=MANIFEST;m.__file__=str(ROOT/'scripts'/Path(__file__).name);return m
async def trial(name):
 row=next(r for r in read(MANIFEST)['rows'] if r['name']==name)
 if row['arm']=='official_terminus_t06':return await official_driver().trial(name)
 source=Path(row['policy_source']);sys.path[:0]=[str(source),str(ROOT),'/cpfs01/pnx/terminal-bench-2-1']
 from power_agent.publication_trace_round186 import install_final_only_publication_dump
 install_final_only_publication_dump()
 spec=importlib.util.spec_from_file_location('fixed_t06_driver304',source/'scripts/fixed_t06_driver_round304.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);m.SOURCE=source;m.MANIFEST=MANIFEST;m.TASKS=Path(row['task_root']).parent
 await m.trial(name)
def analyze():
 rows=[]
 for r in read(MANIFEST)['rows']:
  p=Path(r['outcome'])
  if not p.exists():rows.append(dict(r,phase='pending',valid=False,reward=None,usage=None));continue
  o=read(p)
  if r['arm']=='official_terminus_t06':rows.append(dict(r,**{k:o.get(k) for k in ['phase','valid','reward','exception','usage']}));continue
  reward=o.get('raw_reward');exception=o.get('original_exception');D=p.parent
  evidence=(D/'verifier/reward.txt').exists() and any((D/'verifier'/fn).exists() for fn in ['ctrf.json','test-stdout.txt','test_output.log'])
  valid=o.get('phase')=='terminal' and isinstance(reward,(int,float)) and 0<=reward<=1 and o.get('actual_resources_verified') and o.get('cleanup_complete') and o.get('original_official_verifier') and evidence and (exception is None or exception.get('exception_type')=='AgentTimeoutError')
  rpc=o.get('physical_RPC');usage=dict(input_tokens=rpc.get('known_input_tokens'),output_tokens=rpc.get('known_output_tokens'),requests=rpc.get('requests'),responses=rpc.get('responses'),independently_recorded_rpc=True,complete=o.get('output_charge_verified')) if rpc else None
  rows.append(dict(r,phase=o.get('phase'),valid=bool(valid),reward=reward,exception=exception,usage=usage))
 groups={}
 for benchmark in ['tb21','skillsbench']:
  groups[benchmark]={}
  selected=[r for r in rows if r['benchmark']==benchmark]
  for arm in ARMS:
   part=[r for r in selected if r['arm']==arm];valid=[r for r in part if r['valid']]
   groups[benchmark][arm]=dict(planned=len(part),terminal=sum(r['phase']=='terminal' for r in part),valid=len(valid),full_passes=sum(r['reward']==1 for r in valid),partial_scores=sum(0<r['reward']<1 for r in valid),mean_score=sum(r['reward'] for r in valid)/len(valid) if valid else None)
  right={r['task']:r for r in selected if r['arm']==ARMS[0] and r['valid']};pairs=[(r,right[r['task']]) for r in selected if r['arm']==ARMS[1] and r['valid'] and r['task'] in right];costpairs=[(a,b) for a,b in pairs if a.get('usage') and b.get('usage') and all(x['usage'].get(k) is not None for x in [a,b] for k in ['input_tokens','output_tokens'])]
  groups[benchmark]['paired']=dict(pairs=len(pairs),power_full_passes=sum(a['reward']==1 for a,b in pairs),official_full_passes=sum(b['reward']==1 for a,b in pairs),power_mean_score=sum(a['reward'] for a,b in pairs)/len(pairs) if pairs else None,official_mean_score=sum(b['reward'] for a,b in pairs)/len(pairs) if pairs else None,cost_pairs=len(costpairs),power_input_tokens=sum(a['usage']['input_tokens'] for a,b in costpairs),official_input_tokens=sum(b['usage']['input_tokens'] for a,b in costpairs),power_output_tokens=sum(a['usage']['output_tokens'] for a,b in costpairs),official_output_tokens=sum(b['usage']['output_tokens'] for a,b in costpairs),cost_scope='Power physical RPC versus official Harbor usage; official physical RPC not independently audited. No USD estimate.')
 d=dict(at=now(),planned=352,terminal=sum(r['phase']=='terminal' for r in rows),benchmarks=groups,records=rows,temperature=.6);write(ART/('analysis_'+TAG+'.json'),d);return d

def schedule():
 analyze()
 while True:
  q=read(ART/'official_terminus_round303_20261018/queue.json')
  if q['pending']==0:break
  write(DEST/'queue.json',dict(at=now(),pid=os.getpid(),status='queued_after_existing_official_trials',pending=352,prior_pending=q['pending'],children=[]))
  time.sleep(20)
 driver=official_driver();driver.analyze=analyze;driver.schedule()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--schedule',action='store_true');p.add_argument('--trial');p.add_argument('--analyze',action='store_true');a=p.parse_args()
 if a.prepare:prepare()
 elif a.schedule:schedule()
 elif a.trial:asyncio.run(trial(a.trial))
 elif a.analyze:
  d=analyze();print(d['at'],d['terminal'],d['planned'])
