"""Repeat the clarified63.49/59.92 pair, then isolate the final controller's components."""
import copy
import json
from pathlib import Path
import time
R=Path('/cpfs01/pnx/power_agent');A=R/'artifacts';P=A/'qwen35_evidence_priority_round593_20261114';D=P/'claw_final_repeat596'
def read(p):return json.loads(p.read_text())
def write(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2))
def main():
 D.mkdir(exist_ok=True)
 fcd=read(A/'qwen35_remote_only_round592_20261114/jobs/claw_error_persistent/job.json')
 static=read(A/'qwen35_matched_static_claw_round590_20261113/claw_matched_static/job.json')
 assert fcd['progress_profile']['window']==3 and fcd['progress_profile']['loops'] is False
 assert fcd['seed_tasks']==static['seed_tasks'] and len(fcd['seed_tasks'])==40
 # Calibration uses only the target controller's original public state trace.
 src=Path(fcd['folder'])/'research_replies.jsonl';traces={};cycles=active=0
 for line in src.open():
  if not line.endswith('\n'):continue
  x=json.loads(line);p=x.get('progress_plan') or {}
  if x.get('role')!='main' or not p.get('observed_new_public_cycle'):continue
  s=p['state'];traces.setdefault(x.get('scenario'),[]).append(s);cycles+=1;active+=bool(s.get('active'))
 episodes=[]
 for states in traces.values():
  current=[];turn=-1
  for s in states:
   if s.get('public_turn',0)<=turn and current:episodes.append(current);current=[]
   if s.get('active'):current.append(s['pressure'])
   elif current:episodes.append(current);current=[]
   turn=s.get('public_turn',0)
  if current:episodes.append(current)
 write(D/'schedule_calibration.json',dict(source=str(src),development_seed=111,public_cycles=cycles,active_fraction=active/cycles,mean_episode_length=sum(map(len,episodes))/len(episodes),episodes=episodes))
 jobs=[]
 def add(arm,seed,priority,profile=None,**extra):
  template=static if arm=='matched_static' else fcd
  j=copy.deepcopy(template);name=f'claw_{arm}_s{seed}_round596';folder=D/'jobs'/name
  j.update(id=name,seed=seed,folder=str(folder),port=49600+len(jobs),concurrency=12,environment_preparation_limit=12,live_trial_limit=12,per_backend_live_trial_limit=12,attempt_limit=3,
   endpoint='http://127.0.0.1:18623',endpoints=['http://127.0.0.1:18623'],slot_directory=str(folder/'request_slots'),endpoint_caps538={'http://127.0.0.1:18623':12},gateway_script=str(R/'scripts/experiment_gateway_round593.py'),
   source=str(P/'gateway_source'),source_snapshot=fcd['source_snapshot'],prior_sources=[],reused={},priority=priority,shared_physical_slots=False,claw_template_source579=fcd['claw_template_source579'],omni_api_base552='http://109.22.117.207:18912/v1')
  if profile is not None:j['progress_profile']=profile
  j.update(extra);write(folder/'job.json',j)
  jobs.append(dict(id=name,arm=arm,seed=seed,priority=priority,benchmark='clawarena_audio',folder=str(folder),spec=str(folder/'job.json'),planned=40))
 # First repeat the original seed in both arms, then add three fresh paired seeds.
 add('fcd',111,0);add('matched_static',111,0)
 for seed in (222,333,444):add('fcd',seed,0)
 # The counterpart static runs already use this exact anchor, roster, seed mapping and pool.
 reuse={str(seed):str(P/f'jobs/claw_matched_static_s{seed}') for seed in (222,333,444)}
 profile=fcd['progress_profile']
 for arm,changes in [('restore_loop',dict(loops=True)),('window2',dict(window=2)),('fixed_strength',dict(adaptive=False)),('temperature_only',dict(component_ablation='temperature_only')),('presence_only',dict(component_ablation='presence_only'))]:
  add(arm,222,1,profile=dict(profile,**changes))
 for arm in ('random','periodic'):
  add(arm,222,2,claw_schedule593=arm,schedule_calibration593=str(D/'schedule_calibration.json'))
 write(D/'registration.json',dict(at=time.time(),target=dict(fcd_score=160/252,static_score=151/252,fcd_original_folder=fcd['folder'],static_original_folder=static['folder']),
  frozen_profile=profile,roster=fcd['seed_tasks'],specialists='llm,vlm,omni on all40 scenarios, matching the target63.49/59.92 runs',jobs=jobs,reused_static=reuse,
  priorities=['Repeat original seed111 and three fresh FCD seeds, paired with matching static runs','One-component controls around final error-only window3 policy','Random and periodic schedules calibrated on final error-only window3 public traces'],
  redundant_ablations={'no_error':'Identical to matched static because loop triggering is already off.','no_loop':'Identical to final FCD; use restore_loop instead.'},
  existing_factorial_control=str(P/'jobs/claw_fcd_s222'),existing_factorial_description='Round593 original FCD is loops_on/window2 under the same three-specialist pool; combine with restore_loop(window3),window2(loops_off),and final FCD(loops_off/window3).',
  reporting='Preserve all repeated seeds; report their mean and variability. Do not replace full repeats with selected successful tasks.'))
 retain=Path('/cpfs01/pnx/paper_results/retention.json');x=read(retain)
 if str(D) not in x['active_runtime_paths']:x['active_runtime_paths'].append(str(D))
 write(retain,x)
 print('Registered',len(jobs),'new full40 jobs;',len(reuse),'static repeats reused; calibration cycles',cycles)
if __name__=='__main__':main()
