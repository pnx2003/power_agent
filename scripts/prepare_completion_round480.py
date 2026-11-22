"""Reuse official outcomes; register only OOM repairs, missing cells and tasks."""
import bisect,copy,json,shutil,time
from pathlib import Path
ROOT=Path('/cpfs01/pnx/power_agent');R=ROOT/'artifacts';RUN=R/'experiment_completion_round480_20261101'
PAPERS=['sentry_author','sentinel_author','gwa_author'];MODES=['no_loop','temperature_only','presence_only','no_adaptive','no_error_trigger']
def read(p,default=None):return json.loads(Path(p).read_text()) if Path(p).exists() else ({} if default is None else default)
def write(p,j):p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(j,indent=2,ensure_ascii=False))
def main():
 RUN.mkdir(exist_ok=True);(RUN/'request_slots').mkdir(exist_ok=True)
 sources={'qwen35':R/'completion_rebalance_round433_20261031/audio_campaign/gateway_source','qwen36':R/'qwen36_progress_round378_20261025/gateway_source','glm':R/'glm_baselines_round403_20261027/gateway_source'}
 for tag,src in sources.items():
  dst=RUN/'sources'/tag/'gateway_source'
  if not (dst/'ready480.json').exists():
   shutil.copytree(src,dst,symlinks=True,ignore=shutil.ignore_patterns('__pycache__','*.log'),dirs_exist_ok=True)
   target=dst/'third_party/paper_baselines_round400';target.parent.mkdir(exist_ok=True)
   if not target.exists():target.symlink_to(ROOT/'third_party/paper_baselines_round400',target_is_directory=True)
   for name in ['main_experiment_components_round404.py','automationbench_feedback_round468.py','paper_io_round458.py','paper_history_round455.py','sentry_chat_round400.py','sentry_paper_round400.py','gwa_author_round401.py','clawarena_scenario_round466.py']:
    shutil.copyfile(ROOT/'power_agent'/name,dst/'power_agent'/name)
   shutil.copyfile(R/'sentinel_audit_round459_20261101/source/sentinel_author_round401.py',dst/'power_agent/sentinel_author_round401.py')
   for name in ['sentry_gateway_round400.py','paper_baseline_gateway_round401.py']:
    (dst/'scripts'/name).write_text((ROOT/'scripts'/name).read_text().replace('ROOT = Path(__file__).resolve().parents[1]',f'ROOT = Path({str(ROOT)!r})').replace('ROOT=Path(__file__).resolve().parents[1]',f'ROOT=Path({str(ROOT)!r})'))
   write(dst/'ready480.json',dict(source=str(src),transport_repair=True,method_changed=False))
 data=ROOT/'third_party/ClawArena/ClawArena-Team/data/clawarena-team/scenarios'
 audio=sorted(s.name for s in data.iterdir() if s.is_dir() and any(p.suffix.lower() in ['.wav','.mp3','.flac','.m4a','.ogg'] for p in (s/'workspace').rglob('*')))
 nona=read(R/'clawarena_phase_exploration_round367_20261025/plan.json')['all_tasks']
 errors=[json.loads(x) for x in (R/'gemma_audio_round421_20261030/errors.jsonl').open()];errors.sort(key=lambda x:x['at']);times=[x['at'] for x in errors]
 audit=read(R/'claw_audio_audit_round466_20261101/audit.json');old={g['label']:[Path(p['folder']) for p in g['parts']] for g in audit['groups']}
 oldgroups={('qwen35','fixed_base'):old['base111'],('qwen35','main_claw404'):old['main111']}
 for mode in MODES:oldgroups[('qwen35',f'ablate_claw_{mode}404')]=old[f'ablate_claw_{mode}404_s111']
 for policy in ['fixed_base','typed_adaptive_stall']:oldgroups[('glm',policy)]=[R/f'glm_baselines_round403_20261027/jobs/clawarena_audio_{policy}_s111']
 paths=list(R.glob('*/jobs/clawarena*/job.json'))+list(R.glob('*/*/jobs/clawarena*/job.json'))
 q36_audio={};inventory=[]
 for p in paths:
  j=read(p);model=str(j.get('model',''));campaign=p.parent.parent.parent
  if not model:model=str(read(campaign/'plan.json').get('model',''))
  if not model and (p.parent/'main_model.json').exists():model=str(read(p.parent/'main_model.json'))
  if '3.6' in model and set(j.get('tasks',[]))&set(audio):
   pol=j['policy'];q36_audio.setdefault(pol,[]).append(p.parent)
 for policy in ['fixed_base','main_claw404']:
  candidates=q36_audio.get(policy,[]) or (q36_audio.get('ablate_error_types',[]) if policy=='main_claw404' else [])
  oldgroups[('qwen36',policy)]=[x for x in candidates if read(x/'job.json').get('seed')==111]
 models={'qwen35':'Qwen/Qwen3.5-35B-A3B','qwen36':'Qwen/Qwen3.6-35B-A3B','glm':'glm-5-fp8'}
 ordinary=dict(errors=False,loops=False,adaptive=False,window=2,thought_temperature=.6,action_temperature=.6,thought_presence=0.,action_presence=0.,feedback_mode='typed',action_mode='base')
 profile_template=read(R/'completion_rebalance_round433_20261031/audio_campaign/jobs/clawarena_main_claw404_s777/job.json')['progress_profile']
 jobs=[];cells=[]
 def register(tag,bench,policy,tasks,*,reused=None,prior=None,profile=None,priority=1,config=None,active_source=None):
  identifier=f'{tag}_{bench}_{policy}_s111';folder=RUN/'jobs'/identifier
  spec=dict(id=identifier,tag=tag,model=models[tag],benchmark=bench,evaluation_benchmark=bench,policy=policy,seed=111,tasks=tasks,all_audio_tasks=audio if bench=='clawarena_audio' else [],source=str(RUN/'sources'/tag/'gateway_source'),folder=str(folder),port=38000+len(jobs),concurrency=1 if policy in PAPERS else 2,priority=priority,prior_sources=[str(p) for p in prior or []],reused=reused or {},progress_profile=profile or ordinary,total_output_budget=1000000000,actor_temperature=.7,sentry_playbook_path=str(folder/'playbook.json'),calibration_path=str(R/'sentinel_audit_round459_20261101/monitor.pkl'),embedding_url='http://109.22.117.207:19852/v1',shared_physical_slots=False)
  if config is not None:spec['automation468']=config
  if active_source:spec['active_source']=str(active_source)
  write(folder/'job.json',spec);jobs.append(spec);cells.append(dict(id=identifier,benchmark=bench,model=tag,policy=policy,seed=111,reused=len(reused or {}),pending=len(tasks),folder=str(folder)))
 for tag,policies in [('qwen35',['fixed_base','main_claw404']+[f'ablate_claw_{m}404' for m in MODES]+PAPERS),('glm',['fixed_base','typed_adaptive_stall']),('qwen36',['fixed_base','main_claw404'])]:
  for policy in policies:
   prior=oldgroups.get((tag,policy),[]);reused={};repair=set();evidence=[];profile=None
   for folder in prior:
    j=read(folder/'job.json');profile=j.get('progress_profile',profile);report=read(folder/'report.json');bad=set()
    for p in (folder/'runs').glob('*/*/sessions/main.jsonl'):
     scene=p.parents[1].name
     for line in p.open():
      if '500 Internal Server Error' not in line or '18902' not in line:continue
      x=json.loads(line);at=x.get('timestamp',0);idx=bisect.bisect_right(times,at)-1
      if idx>=0:
       e=errors[idx];lag=at-e['at']
       if 0<=lag<=.1 and e.get('type')=='OutOfMemoryError':bad.add(scene);evidence.append(dict(scenario=scene,notification_at=at,error_at=e['at'],lag_seconds=lag,old_folder=str(folder)))
    repair|=bad
    for s in report.get('scenarios',[]):
     scene=s['scenario_id'];expected=len(read(data/scene/'questions.json',[]))
     if scene in audio and scene not in bad and s.get('rounds_total')==expected:reused.setdefault(scene,dict(source=str(folder),scenario=s))
   for scene in repair:reused.pop(scene,None)
   if profile is None:
    profile=copy.deepcopy(profile_template if policy!='fixed_base' and policy not in PAPERS else ordinary)
    if policy.startswith('ablate_claw_'):profile['component_ablation']=policy[len('ablate_claw_'):-3]
   pending=[t for t in audio if t not in reused]
   register(tag,'clawarena_audio',policy,pending,reused=reused,prior=prior,profile=profile,priority=0 if repair else 1)
   write(Path(jobs[-1]['folder'])/'oom_repair_evidence.json',dict(confirmed_oom_scenarios=sorted(repair),evidence=evidence,classification='Own HTTP500 notification matched service OutOfMemoryError within100ms; ordinary task memory discussion is not a service OOM.',old_zero_scores_retained=True,scenario_is_replay_unit=True))
 # AutomationBench: reuse the selected main/base and existing component outcomes.
 canonical=[t['name'] for t in read(R/'automationbench_search_round468_20261101/inventory.json')['tasks']]
 config=read(R/'automationbench_full_candidate_round470_20261101/shards/0/job.json').get('automation468')
 if config is None:
  from power_agent.automationbench_feedback_round468 import CONFIGS
  config=CONFIGS['auto_typed_balanced_p2468']
 from power_agent.automationbench_feedback_round468 import ablation
 for mode in ['no_error','no_loop','no_adaptive','temperature_only','presence_only']:
  name='auto_typed_balanced_p2468_'+mode;reused={};prior=[]
  for phase in ['pilot','confirmation','full']:
   f=R/'automationbench_search_round468_20261101/arms'/name/phase
   if f.exists():
    prior.append(f)
    for p in sorted(f.glob('attempt*.completed.jsonl')):
     for line in p.open():
      if not line.endswith('\n'):continue
      x=json.loads(line);info=x.get('info') or {};info=json.loads(info) if isinstance(info,str) else info
      if not x.get('error') and not (x.get('_debug') or {}).get('errors') and info.get('task_name'):reused.setdefault(info['task_name'],dict(raw=x,source=str(p)))
  register('qwen35','automationbench',name,[t for t in canonical if t not in reused],reused=reused,prior=prior,profile=ordinary,priority=2,config=ablation(config,mode))
 for policy in PAPERS:register('qwen35','automationbench',policy,canonical,priority=2)
 write(RUN/'registration.json',dict(at=time.time(),jobs=jobs,primary_seed=111,optional_seeds=[777,888],extra_seeds_after_mandatory=True,resources_stop_at_epoch=1793583000,stop_new_requests_on_four_hosts_at_epoch=1793581200,skills_existing_preserved=True,scope='Reuse valid first outcomes including zeros; OOM repairs only for existing audio; missing author/ablation cells remain required.'))
 write(RUN/'coverage_matrix.json',dict(at=time.time(),cells=cells,audio_scenarios=21,rounds_per_full_audio_arm=131,seed_policy='111 retained as primary;777/888 stay separate and do not replace valid111 scores.',active_existing=[str(R/'sentry_tb_repair_round476_20261101'),str(R/'automationbench_full_candidate_round470_20261101')]))
 print(json.dumps(dict(jobs=len(jobs),audio_pending=sum(len(j['tasks']) for j in jobs if j['benchmark']=='clawarena_audio'),audio_reused=sum(len(j['reused']) for j in jobs if j['benchmark']=='clawarena_audio'),automation_pending=sum(len(j['tasks']) for j in jobs if j['benchmark']=='automationbench')),indent=2))
if __name__=='__main__':main()
