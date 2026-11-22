"""Full 89-task evaluation of the three frozen hybrid policies, reusing round295."""
import argparse, asyncio, importlib.util, json, os, shutil, subprocess, sys, time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
ROOT=Path('/cpfs01/pnx/power_agent'); ART=ROOT/'artifacts'
TAG='hybrid_full_round299_20261018'; OLD='hybrid_sampling_round295_20261018'
SOURCE=ART/('tb21_source_'+TAG); DEST=ART/TAG; MANIFEST=ART/('tb21_manifest_'+TAG+'.json')
PYTHON='/cpfs01/pnx/miniconda3/envs/tb2.1/bin/python'
HOSTS=[f'http://109.22.128.{n}:18600/v1' for n in [162,148,147,157,161,144,150]]+['http://127.0.0.1:18610/v1']
ARMS=['hybrid_full15','hybrid_thought15','hybrid_thought05']
sys.path[:0]=[str(ROOT),'/cpfs01/pnx/terminal-bench-2-1']
def now():return datetime.now(timezone.utc).isoformat()
def read(p):return json.loads(Path(p).read_text())
def write(p,d):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp')
 with t.open('w') as f:json.dump(d,f,ensure_ascii=False,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())
 t.replace(p)
def prepare():
 assert not MANIFEST.exists(), 'Preserve registered experiment'
 old=read(ART/f'tb21_manifest_{OLD}.json');base=read(ART/'tb21_manifest_qwen35_two_methods_seven_hosts_round285_20261018.json')
 native=read(ART/'tb21_full80k_manifest_qwen35_round90_20261014.json')
 tasks=sorted({r['task'] for r in native['rows'] if r.get('stage')!='qualification'});assert len(tasks)==89
 shutil.copytree(old['source_snapshot'],SOURCE,ignore=shutil.ignore_patterns('__pycache__'))
 shutil.copyfile(__file__,SOURCE/'scripts'/Path(__file__).name);DEST.mkdir(exist_ok=True)
 # Flush registry data before atomic replacement on the shared filesystem.
 registry=SOURCE/'scripts/shared_endpoint_actor_reservations.py';s=registry.read_text();needle="            temporary.write_text(json.dumps(data, indent=2) + '\\n')"
 assert needle in s
 s=s.replace(needle,"            with temporary.open('w') as stream:\n                stream.write(json.dumps(data, indent=2) + '\\n')\n                stream.flush()\n                os.fsync(stream.fileno())")
 registry.write_text(s)
 from harbor.models.trial.config import TrialConfig
 rows=[dict(r,reused_round295=True) for r in old['rows']];remaining=[t for t in tasks if t not in old['tasks']]
 for i,task in enumerate(remaining):
  previous=next(r for r in base['rows'] if r['task']==task and r['arm']=='native_screen_feedback_recipe')
  for j,arm in enumerate(ARMS):
   c=read(previous['configuration']);name=f'tb21-{arm}-{task}-{TAG}';endpoint=HOSTS[(i*3+j)%8]
   c.update(trial_name=name,trials_dir=str(ART/f'tb21_trials_{TAG}'))
   c['agent'].update(name=arm,concurrency_group=name,import_path='power_agent.hybrid_length_feedback_round295:HybridLengthFeedbackAgent')
   c['agent']['kwargs'].update(experiment_arm=arm,api_base=endpoint,repair_index_path=str(SOURCE/'repair_memory.json'),experience_index_path=str(SOURCE/'compiled_training_experience.json'))
   c['environment']['import_path']='scripts.hybrid_environment_round295:HybridExperimentEnvironment';c['environment']['kwargs']['infrastructure_task']=task
   assert c['agent']['kwargs']['llm_kwargs']['max_tokens']==80000
   TrialConfig.model_validate(c);path=ART/f'tb21_configs_{TAG}'/(name+'.json');write(path,c)
   public=SOURCE/'task_public_inputs'/task;public.mkdir(parents=True,exist_ok=True)
   for filename in ['instruction.md','task.toml']:shutil.copyfile(Path(c['task']['path'])/filename,public/filename)
   rows.append(dict(name=name,arm=arm,task=task,endpoint=endpoint,seed=previous['seed'],pool='full89-hybrid',stage='full89_extension',configuration=str(path),outcome=str(Path(c['trials_dir'])/name/'outcome.json'),reused_round295=False))
 assert len(rows)==267 and len({(r['arm'],r['task']) for r in rows})==267
 write(MANIFEST,dict(at=now(),tag=TAG,rows=rows,tasks=tasks,arms=ARMS,source_snapshot=str(SOURCE),planned=267,new_attempts=195,reused_attempts=72,includes_original16=True,cap_per_endpoint=8,original_resources_and_timeouts=True,reply_cap=80000,scope='Full89 exploratory evaluation of three frozen round295 policies. Reuse all72 round295 attempts, including failures and ungraded results; no outcome-based reruns. Historical native is round90 plus explicitly labeled infrastructure refills.'))
 print('Registered267 cells:72 reused/in-flight,195 new',flush=True)
async def trial(name):
 sys.path[:0]=[str(SOURCE),str(ROOT),'/cpfs01/pnx/terminal-bench-2-1']
 from power_agent.publication_trace_round186 import install_final_only_publication_dump
 install_final_only_publication_dump()
 from scripts import tb21_two_machine_round68 as driver
 driver.SOURCE=SOURCE;driver.MANIFEST=MANIFEST
 await driver.trial(name)
def analyze():
 from scripts import validate_two_sampling_methods_round285 as helper
 m=read(MANIFEST);rows=[dict(r,**helper.outcome_summary(r['outcome']),seconds=helper.elapsed_seconds(r['outcome'])) for r in m['rows']]
 controls=read(ART/'tb21_analysis_qwen35_missing_scores_refill_round289_20261018.json')['records'];arms={}
 for arm in ARMS:
  selected=[r for r in rows if r['arm']==arm];comparisons={}
  for ref in ['native_stats','length_thought_native','native_screen_feedback_recipe']:
   right={r['task']:r for r in controls if r['arm']==ref and r['valid']};pairs=[(r,right[r['task']]) for r in selected if r['valid'] and r['task'] in right]
   comparisons[ref]=dict(pairs=len(pairs),candidate_successes=sum(a['reward']==1 for a,b in pairs),reference_successes=sum(b['reward']==1 for a,b in pairs),wins=sum(a['reward']>b['reward'] for a,b in pairs),losses=sum(a['reward']<b['reward'] for a,b in pairs),costs=helper.cost_comparison(selected+controls,arm,ref))
  arms[arm]=dict(planned=89,terminal=sum(r['phase']=='terminal' for r in selected),valid=sum(r['valid'] for r in selected),successes=sum(r['valid'] and r['reward']==1 for r in selected),comparisons=comparisons)
 result=dict(at=now(),planned=267,terminal=sum(r['phase']=='terminal' for r in rows),arms=arms,records=rows,scope=m['scope'],includes_original16=True)
 write(ART/f'tb21_analysis_{TAG}.json',result);return result
def live_processes():
 out={}
 for p in Path('/proc').iterdir():
  if not p.name.isdigit():continue
  try:
   args=(p/'cmdline').read_bytes().split(b'\0');stat=(p/'stat').read_text().rsplit(')',1)[1].split()[0]
   if stat!='Z' and b'--trial' in args:out[int(p.name)]=[a.decode(errors='replace') for a in args]
  except (FileNotFoundError,ProcessLookupError,PermissionError):pass
 return out
def schedule():
 from scripts.validate_two_sampling_methods_round285 import server_info
 info=[server_info(e) for e in HOSTS];write(DEST/'endpoint_readiness.json',info);assert all(r['compatible'] for r in info)
 m=read(MANIFEST);pending=[r for r in m['rows'] if not r['reused_round295']];children={};last_analysis=0;analysis_child=None
 while True:
  procs=live_processes();occupied=Counter();names={r['name']:r for r in m['rows']}
  for args in procs.values():
   n=args[args.index('--trial')+1]
   if n in names:occupied[names[n]['endpoint']]+=1
  for r in list(pending):
   if Path(r['outcome']).exists():pending.remove(r);continue
   if occupied[r['endpoint']]>=8:continue
   assert not (Path(r['outcome']).parent/'physical-rpc.jsonl').exists()
   with (DEST/(r['name']+'.log')).open('ab') as stream:
    p=subprocess.Popen([PYTHON,str(SOURCE/'scripts'/Path(__file__).name),'--trial',r['name']],cwd=SOURCE,stdin=subprocess.DEVNULL,stdout=stream,stderr=stream,start_new_session=True)
   children[r['name']]=p;pending.remove(r);occupied[r['endpoint']]+=1
  write(DEST/'queue.json',dict(at=now(),pid=os.getpid(),pending=len(pending),live_workers_by_endpoint=dict(occupied),children=[dict(name=n,pid=p.pid,exit_code=p.poll()) for n,p in children.items()]))
  # Keep costly historical report accounting out of the admission loop.
  if time.monotonic()-last_analysis>=60:
   with (DEST/'analysis.log').open('ab') as stream:
    if analysis_child is None or analysis_child.poll() is not None:
     analysis_child=subprocess.Popen([PYTHON,str(ROOT/'scripts'/Path(__file__).name),'--analyze'],cwd=ROOT,stdin=subprocess.DEVNULL,stdout=stream,stderr=stream,start_new_session=True)
     (DEST/'analysis.pid').write_text(str(analysis_child.pid))
   last_analysis=time.monotonic()
  if not pending and all(p.poll() is not None for p in children.values()):
   write(DEST/'terminal.json',dict(at=now(),exit_codes={n:p.returncode for n,p in children.items()}));break
  time.sleep(10)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--schedule',action='store_true');p.add_argument('--analyze',action='store_true');p.add_argument('--trial');args=p.parse_args()
 if args.prepare:prepare()
 elif args.schedule:schedule()
 elif args.trial:asyncio.run(trial(args.trial))
 elif args.analyze:
  d=analyze();print(d['at'],d['terminal'],d['planned'])
