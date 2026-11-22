"""One explicit refill of the eight ungraded full89 hybrid cells."""
import argparse,asyncio,json,os,shutil,subprocess,sys,tarfile,time
from pathlib import Path
ROOT=Path('/cpfs01/pnx/power_agent');ART=ROOT/'artifacts';TAG='hybrid_missing_refill_round302_20261018';SOURCE=ART/('tb21_source_'+TAG);DEST=ART/TAG;MANIFEST=ART/f'tb21_manifest_{TAG}.json'
PYTHON='/cpfs01/pnx/miniconda3/envs/tb2.1/bin/python';HOSTS=[f'http://109.22.128.{n}:18600/v1' for n in [162,148,147,157,161,144,150]]+['http://127.0.0.1:18610/v1']
sys.path[:0]=[str(ROOT),'/cpfs01/pnx/terminal-bench-2-1']
from scripts.validate_hybrid_full_round299 import read,write,now

def prepare():
 assert not MANIFEST.exists(),'Preserve registered refills'
 report=read(ART/'tb21_analysis_hybrid_full_round299_20261018.json');old=read(ART/'tb21_manifest_hybrid_full_round299_20261018.json')
 missing=[r for r in report['records'] if r['phase']=='terminal' and not r['valid']];assert len(missing)==8
 shutil.copytree(old['source_snapshot'],SOURCE,ignore=shutil.ignore_patterns('__pycache__'));DEST.mkdir(exist_ok=True)
 shutil.copyfile(ROOT/'scripts/hybrid_refill_environment_round302.py',SOURCE/'scripts/hybrid_refill_environment_round302.py');shutil.copyfile(__file__,SOURCE/'scripts'/Path(__file__).name)
 driver=SOURCE/'scripts/tb21_two_machine_round68.py';s=driver.read_text();needle="            if cleaned:\n                release(claim['token'], 'original_task_terminal_and_cleaned')"
 assert needle in s;s=s.replace(needle,"            outcome.update(phase='terminal', finished_at=stamp(), seconds=time.monotonic()-started)\n            write(directory / 'outcome.json', outcome)\n"+needle);driver.write_text(s)
 from harbor.models.trial.config import TrialConfig
 rows=[]
 for i,r in enumerate(missing):
  c=read(r['configuration']);name=f'tb21-{r["arm"]}-{r["task"]}-{TAG}';endpoint=HOSTS[i%8]
  c.update(trial_name=name,trials_dir=str(ART/f'tb21_trials_{TAG}'));c['agent']['concurrency_group']=name
  c['agent']['kwargs'].update(api_base=endpoint,repair_index_path=str(SOURCE/'repair_memory.json'),experience_index_path=str(SOURCE/'compiled_training_experience.json'))
  c['environment']['import_path']='scripts.hybrid_refill_environment_round302:CachedHybridRefillEnvironment'
  assert c['agent']['kwargs']['llm_kwargs']['max_tokens']==80000
  TrialConfig.model_validate(c);p=ART/f'tb21_configs_{TAG}'/(name+'.json');write(p,c)
  rows.append(dict(name=name,arm=r['arm'],task=r['task'],seed=r['seed'],endpoint=endpoint,pool='hybrid-missing-refill',configuration=str(p),outcome=str(Path(c['trials_dir'])/name/'outcome.json'),original_outcome=r['outcome'],original_configuration=r['configuration'],reason=r['exception']['exception_type']))
 # Only public files; transfer happens after actor completion, before verifier.
 cache=ART/'grader_cache_round294_20261018'
 with tarfile.open(DEST/'grader-cache.tar.gz','w:gz',compresslevel=1) as tar:
  tar.add(cache/'uv-cache',arcname='root/.cache/uv');tar.add(cache/'mnist/MNIST',arcname='app/data/MNIST')
 write(MANIFEST,dict(at=now(),tag=TAG,rows=rows,planned=8,source_snapshot=str(SOURCE),original_manifest=str(ART/'tb21_manifest_hybrid_full_round299_20261018.json'),all_original_attempts_retained=True,model_sampling_timeouts_unchanged=True,whole_reply_cap=80000,cache_only_after_actor=True,one_refill_each=True,unknown_not_zero=True,cost_policy='Original plus refill spent usage, including unsuccessful and ungraded attempts.'))
 print('Registered8 refills; original results preserved',flush=True)
async def trial(name):
 sys.path[:0]=[str(SOURCE),str(ROOT),'/cpfs01/pnx/terminal-bench-2-1']
 from power_agent.publication_trace_round186 import install_final_only_publication_dump
 install_final_only_publication_dump()
 from scripts import tb21_two_machine_round68 as driver
 driver.SOURCE=SOURCE;driver.MANIFEST=MANIFEST
 await driver.trial(name)
def analyze():
 from scripts import validate_two_sampling_methods_round285 as helper
 original=read(ART/'tb21_analysis_hybrid_full_round299_20261018.json');lookup={(r['arm'],r['task']):dict(r) for r in original['records']};refills=[]
 for row in read(MANIFEST)['rows']:
  s=helper.outcome_summary(row['outcome']);refills.append(dict(row,**s));key=row['arm'],row['task'];old=lookup[key];new=dict(old)
  if s['valid']:new.update(**s,outcome=row['outcome'],refilled=True,original_outcome=row['original_outcome'])
  if s['phase']=='terminal':
   a=old.get('physical_RPC') or {};b=s.get('physical_RPC') or {};new['physical_RPC']={k:a.get(k,0)+b.get(k,0) for k in ['requests','responses','valid_output_responses','known_input_tokens','known_output_tokens']};new['billing']=bool(old.get('billing') and s.get('billing'));new['seconds']=None
  lookup[key]=new
 rows=list(lookup.values());controls=read(ART/'tb21_analysis_qwen35_missing_scores_refill_round289_20261018.json')['records'];arms={}
 for arm in ['hybrid_full15','hybrid_thought15','hybrid_thought05']:
  selected=[r for r in rows if r['arm']==arm];comparisons={}
  for ref in ['native_stats','length_thought_native','native_screen_feedback_recipe']:
   right={r['task']:r for r in controls if r['arm']==ref and r['valid']};pairs=[(r,right[r['task']]) for r in selected if r['valid'] and r['task'] in right]
   comparisons[ref]=dict(pairs=len(pairs),candidate_successes=sum(a['reward']==1 for a,b in pairs),reference_successes=sum(b['reward']==1 for a,b in pairs),costs=helper.cost_comparison(selected+controls,arm,ref))
  arms[arm]=dict(planned=89,valid=sum(r['valid'] for r in selected),successes=sum(r['valid'] and r['reward']==1 for r in selected),comparisons=comparisons)
 d=dict(at=now(),refill_planned=8,refill_terminal=sum(r['phase']=='terminal' for r in refills),refills=refills,arms=arms,records=rows,scope='Full89 including original16 plus explicitly labeled ungraded-attempt refills; all original+refill costs retained.')
 write(ART/f'tb21_analysis_{TAG}.json',d);return d

def schedule():
 children=[]
 for r in read(MANIFEST)['rows']:
  assert not Path(r['outcome']).parent.exists()
  with (DEST/(r['name']+'.log')).open('ab') as f:p=subprocess.Popen([PYTHON,str(SOURCE/'scripts'/Path(__file__).name),'--trial',r['name']],cwd=SOURCE,stdin=subprocess.DEVNULL,stdout=f,stderr=f,start_new_session=True)
  children.append((r,p))
 while True:
  write(DEST/'queue.json',dict(at=now(),pid=os.getpid(),rows=[dict(r,pid=p.pid,exit_code=p.poll()) for r,p in children]));analyze()
  if all(p.poll() is not None for r,p in children):break
  time.sleep(30)
 write(DEST/'terminal.json',dict(at=now(),exit_codes=[p.returncode for r,p in children]))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--schedule',action='store_true');p.add_argument('--trial');p.add_argument('--analyze',action='store_true');a=p.parse_args()
 if a.prepare:prepare()
 elif a.schedule:schedule()
 elif a.trial:asyncio.run(trial(a.trial))
 elif a.analyze:print(analyze()['refill_terminal'])
