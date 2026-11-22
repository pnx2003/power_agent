"""Register frozen whole-configuration experiments before observing new results."""
import copy
import json
from pathlib import Path
import shutil
import time
R=Path('/cpfs01/pnx/power_agent');D=R/'artifacts/qwen35_evidence_priority_round593_20261114'
def read(p):return json.loads(p.read_text())
def write(p,v):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,indent=2,ensure_ascii=False))
def main():
 source=D/'gateway_source'
 if not (source/'evidence_ready.json').exists():
  shutil.copytree(R/'artifacts/qwen35_remote_only_round592_20261114/gateway_source',source,ignore=shutil.ignore_patterns('__pycache__'),dirs_exist_ok=True)
  for name in ('skills_params_round509.py','evidence_controls_round593.py'):
   shutil.copyfile(R/'power_agent'/name,source/'power_agent'/name)
  # Add explicit replication seeds and full actor+auxiliary usage accounting.
  p=source/'scripts/sentry_gateway_round400.py';s=p.read_text()
  s=s.replace('sessions, locks, spent = {}, {}, {}','sessions, locks, spent = {}, {}, {}\nordinals593 = {}')
  s=s.replace("spent.setdefault(key, 0)","spent.setdefault(key, 0)\n        usage593 = dict(prompt_tokens=0,completion_tokens=0,total_tokens=0)\n        ordinals593.setdefault(key,0)")
  s=s.replace("backend = transport.backend_context.get()", "backend = transport.backend_context.get()\n            ordinals593[key] += 1\n            payload = dict(payload,seed=(JOB['seed']*1000003+ordinals593[key])%2147483647)")
  s=s.replace("spent[key] += result['usage']['completion_tokens']", "spent[key] += result['usage']['completion_tokens']\n            for field in usage593:usage593[field] += result.get('usage',{}).get(field,0)")
  # The actor must receive its seed through the native sampling audit.
  s=s.replace("actor_audit = dict(audit, random_draw=0.","ordinals593[key] += 1\n            actor_audit = dict(audit, native_seed=(JOB['seed']*1000003+ordinals593[key])%2147483647, random_draw=0.")
  s=s.replace('if not error:\n                return result',"if not error:\n                result['usage'] = dict(usage593)\n                return result")
  p.write_text(s);compile(s,str(p),'exec')
  write(source/'evidence_ready.json',dict(at=time.time(),parent='round592',context_exhaustion_http400=True,sentry_full_usage=True))
 old=R/'artifacts/experiment_completion_round480_20261101/jobs/qwen35_clawarena_audio_main_claw404_s111/research_replies.jsonl'
 if not old.exists():old=Path('/cpfs01/pnx/paper_results/runs/experiment_completion_round480_20261101/jobs/qwen35_clawarena_audio_main_claw404_s111/research_replies.jsonl')
 traces={};cycles=active=0
 for line in old.open():
  if not line.endswith('\n'):continue
  x=json.loads(line);p=x.get('progress_plan') or {}
  if x.get('role')!='main' or not p.get('observed_new_public_cycle'):continue
  state=p['state'];traces.setdefault(x.get('scenario'),[]).append(state);cycles+=1;active+=bool(state.get('active'))
 episodes=[]
 for states in traces.values():
  current=[];turn=-1
  for s in states:
   if s.get('public_turn',0)<=turn and current:episodes.append(current);current=[]
   if s.get('active'):current.append(s['pressure'])
   elif current:episodes.append(current);current=[]
   turn=s.get('public_turn',0)
  if current:episodes.append(current)
 calibration=dict(development_seed=111,source=str(old),public_cycles=cycles,active_cycles=active,
  active_fraction=active/cycles,mean_episode_length=sum(map(len,episodes))/len(episodes),episodes=episodes,
  match='Expected episode duration and pressure marginals; actual intervention statistics recorded per arm')
 write(D/'claw_schedule_calibration.json',calibration)
 previous=R/'artifacts/qwen35_remote_only_round592_20261114/jobs'
 claw=read(previous/'claw_error_persistent/job.json')
 claw['progress_profile']=read(R/'artifacts/experiment_completion_round480_20261101/jobs/qwen35_clawarena_audio_main_claw404_s111/job.json')['progress_profile']
 skills=read(R/'artifacts/qwen35_paper_gaps_round579_20261112/jobs/shared_phase_parameters_skills_full/job.json')
 pilot=read(R/'artifacts/exploration_window_round509_20261103/jobs/qwen35_skillsbench_coupled_recovery_pilot_s111/job.json')
 skills['skills509']=pilot['skills509'];skills['progress_profile']=pilot['progress_profile'];skills['progress_profile'].pop('component_ablation',None)
 skills['policy']=pilot['policy']
 tasks=read(R/'artifacts/main_method_research_round445_20261031/registration.json')['skills']['canonical_tasks']
 skills['tasks']=skills['seed_tasks']=tasks
 auto=read(previous/'auto_coupled_search/job.json')
 auto_static=read(previous/'auto_matched_anchor/job.json')
 sentry=read(R/'artifacts/qwen35_sentry_current_setting_round589_20261113/automation_sentry/job.json')
 tb=read(R/'artifacts/qwen35_paper_gaps_round579_20261112/jobs/shared_phase_parameters_tb_full/job.json')
 specs=[]
 def add(template,name,seed,priority,**extra):
  j=copy.deepcopy(template);f=D/'jobs'/name
  for key in ('routing_ablation579','admission_deadline_epoch579','phase','skills_workers_by_phase562','spare_capacity540','prior_sources','reused','stop_experiment_round532'):
   j.pop(key,None)
  j.update(id=name,seed=seed,folder=str(f),source=str(source),gateway_script=str(R/'scripts/experiment_gateway_round593.py'),
   port=49300+len(specs),concurrency=12,priority=priority,endpoint='http://127.0.0.1:18623',endpoints=['http://127.0.0.1:18623'],
   slot_directory=str(f/'request_slots'),endpoint_caps538={'http://127.0.0.1:18623':12},shared_physical_slots=False,
   prior_sources=[],reused={},wait_for_skills_round480=False,environment_preparation_limit=4,
   live_trial_limit=12,per_backend_live_trial_limit=12,agentbay_key_soft_cap=200,backend_read_timeout=7200.,attempt_limit=3)
  if j['benchmark']=='clawarena_audio':j['environment_preparation_limit']=12
  j.update(extra);j['sentry_playbook_path']=str(f/'playbook.json')
  if 'seed_tasks' not in j:j['seed_tasks']=list(j['tasks'])
  write(f/'job.json',j)
  specs.append(dict(id=name,benchmark=j['benchmark'],planned=len(j['tasks']),priority=priority,seed=seed,spec=str(f/'job.json'),folder=str(f),arm=extra.get('evidence_arm593',name)))
 # Interleave independent arms and seeds; six Claw + three Skills jobs start first.
 for seed in (222,333,444):
  for arm in ('fcd','matched_static','random','periodic'):
   extra=dict(evidence_arm593=arm)
   if arm=='matched_static':extra['progress_profile']=dict(claw['progress_profile'],errors=False,loops=False)
   elif arm in ('random','periodic'):extra.update(claw_schedule593=arm,schedule_calibration593=str(D/'claw_schedule_calibration.json'))
   add(claw,f'claw_{arm}_s{seed}',seed,0,**extra)
  for arm in ('fcd','matched_static'):
   add(skills,f'skills_{arm}_s{seed}',seed,0,evidence_arm593=arm,**({'skills_ablation593':'matched_static'} if arm=='matched_static' else {}))
 for arm in ('no_error','no_loop','constant_intensity','temperature_only','presence_only'):
  add(skills,f'skills_{arm}_s222',222,0,skills_ablation593=arm,evidence_arm593=arm)
 for seed in (222,333,444):
  for arm,template in (('fcd',auto),('matched_static',auto_static),('sentry',sentry)):
   add(template,f'auto_{arm}_s{seed}',seed,1,evidence_arm593=arm)
 # Transfer exactly the Claw recipe and anchor, without tuning on TB2.1.
 for arm in ('fcd','matched_static'):
  add(tb,f'tb_claw_transfer_{arm}_s222',222,2,policy='main_claw404' if arm=='fcd' else 'fixed_explore',evidence_arm593=arm)
 for budget in (65536,131072):
  for arm,template in (('fcd',auto),('matched_static',auto_static),('sentry',sentry)):
   add(template,f'auto_budget{budget}_{arm}_s222',222,3,evidence_arm593=arm,total_output_budget=budget,matched_output_budget593=True)
 write(D/'registration.json',dict(at=time.time(),model='Qwen/Qwen3.5-35B-A3B',machines=9,per_host_cap=12,seeds=[222,333,444],
  maximum_physical_requests=108,jobs=specs,analysis=['paired scenario/task confidence intervals','seed mean and standard deviation','public-error recovery within 2-3 cycles','loop rate','actual intervention frequency and pressure','all actor and auxiliary token costs'],
  branch_analysis='No environment-state snapshots available; randomized full-trajectory controls are used instead of transcript replay.',
  frozen_configs=dict(claw='paper FCD63.89 development seed111',skills='final coupled controller12.88 development seed111',automation='round592 coupled_search full60032.63 development seed111')))
 retention=Path('/cpfs01/pnx/paper_results/retention.json');v=read(retention)
 for key in ('active_and_infrastructure_families','protected_families','active_runtime_paths'):
  if str(D) not in v[key]:v[key].append(str(D))
 v['at']=time.time();write(retention,v)
 print(json.dumps(dict(jobs=len(specs),tasks=sum(x['planned'] for x in specs),p0_tasks=sum(x['planned'] for x in specs if x['priority']==0),calibration_cycles=cycles)))
if __name__=='__main__':main()
