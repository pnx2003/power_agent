"""Register the ordered, user-authorized 39-hour model and benchmark campaign."""
import copy,json,random,time
from datetime import datetime,timezone,timedelta
from pathlib import Path
from power_agent.automationbench_feedback_round468 import CONFIGS
R=Path('/cpfs01/pnx/power_agent');A=R/'artifacts';D=A/'exploration_window_round509_20261103';D.mkdir(exist_ok=True)
def read(p):return json.loads(Path(p).read_text())
def write(p,v):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,indent=2))
if (D/'registration.json').exists():raise SystemExit('Already registered')
started=time.time();deadline=started+39*3600;jobs=[];port=43000
models={'qwen35':dict(model='Qwen/Qwen3.5-35B-A3B',endpoints=['http://109.22.128.141:18600'],source=str(A/'automation_tune_round488_20261102/sources/qwen35/gateway_source')),'qwen36':dict(model='Qwen/Qwen3.6-35B-A3B',endpoints=['http://109.22.117.207:18610'],source=str(A/'experiment_completion_round480_20261101/sources/qwen36/gateway_source')),'glm':dict(model='glm-5-fp8',endpoints=['http://109.22.128.145:8000'],source=str(A/'glm_baselines_round403_20261027/gateway_source'))}
shared=D/'skills_assets';shared.mkdir(exist_ok=True)
for name in ('assets','skills_template.json'):
 p=shared/name
 if not p.exists():p.symlink_to(A/'glm_joint_tuning_round505_20261103/skills'/name)
auto_tasks=read(A/'experiment_completion_round480_20261101/jobs/qwen36_automationbench_auto_typed_balanced_p2468_s111/job.json')['tasks']
skills_template=read(A/'glm_joint_tuning_round505_20261103/skills/jobs/glm_anchor_cautious_pilot_s111/job.json');skills_tasks=skills_template['seed_tasks']
baseprofile=dict(errors=False,loops=False,adaptive=False,window=2,thought_temperature=.6,action_temperature=.6,thought_presence=0.,action_presence=0.,feedback_mode='typed',action_mode='base')
mainprofile=read(A/'main_ablation_round404_20261027/node189/campaign/jobs/skillsbench_ablate_skills_no_loop404_s111/job.json')['progress_profile'];mainprofile=dict(mainprofile,errors=True,loops=True,component_ablation='')
autotemplate=read(A/'experiment_completion_round480_20261101/jobs/qwen36_automationbench_auto_typed_balanced_p2468_s111/job.json')
def add(tag,bench,variant,phase,tasks,seed=111,kind='search',config=None,priority=2,folder=None,runner='run_experiment_job_round509.py',template=None):
 global port
 f=folder or D/'jobs'/f'{tag}_{bench}_{variant}_{phase}_s{seed}';f.mkdir(parents=True,exist_ok=True)
 j=copy.deepcopy(template or (autotemplate if bench=='automationbench' else skills_template));m=models[tag];port+=1
 j.update(id=f.name,folder=str(f),tag=tag,model=m['model'],served_model=m['model'],endpoint=m['endpoints'][0],endpoints=m['endpoints'],source=m['source'],benchmark=bench,evaluation_benchmark=bench,policy='fixed_base' if variant=='base' else ('auto_typed_balanced_p2468' if bench=='automationbench' else 'typed_adaptive_stall'),seed=seed,tasks=tasks,seed_tasks=auto_tasks if bench=='automationbench' else skills_tasks,port=port,concurrency=4 if tag!='glm' else 8,shared_physical_slots=False,slot_directory=str(D/(tag+'_slots')),shared_assets=str(shared),skills_template_path=str(shared/'skills_template.json'),gateway_script=str(R/'scripts/experiment_gateway_round509.py'),progress_profile=copy.deepcopy(baseprofile if bench=='automationbench' or variant=='base' else mainprofile),prior_sources=[],reused={},wait_for_skills_round480=False)
 j.pop('skills505',None);j.pop('tuning506',None);j.pop('tuning503',None)
 if bench=='automationbench':
  if variant=='base':j.pop('automation468',None)
  else:j.update(automation468=config or dict(CONFIGS['auto_typed_balanced_p2468']),calibration509=kind=='search')
 elif config:
  j['skills509']=config;j['progress_profile']['window']=config['window'];j['concurrency']=4
 if tag=='glm':j['concurrency']=8 if bench=='automationbench' else 4
 write(f/'job.json',j)
 entry=dict(id=f.name,tag=tag,benchmark=bench,variant=variant,phase=phase,kind=kind,priority=priority,seed=seed,folder=str(f),spec=str(f/'job.json'),runner=runner,planned=len(tasks),tasks=tasks)
 jobs.append(entry);return entry
# Complete Qwen3.6 controls/main first. Reuse finished TB main and Claw results.
for bench,tasks in [('automationbench',auto_tasks),('skillsbench',skills_tasks)]:
 for variant in ('base','main'):add('qwen36',bench,variant,'full',tasks,kind='formal',priority=0)
# The remaining four TB Base tasks preserve the existing source and seeds.
tb=read(A/'experiment_completion_round480_20261101/tb_jobs/qwen36_fixed_base/job.json');tb.update(endpoint=models['qwen36']['endpoints'][0],endpoints=models['qwen36']['endpoints'],concurrency=4,environment_preparation_limit=4,live_trial_limit=4,per_backend_live_trial_limit=4,served_model=models['qwen36']['model'],tag='qwen36')
f=D/'jobs/qwen36_terminalbench_base_missing_s111';f.mkdir(exist_ok=True);tb.update(id=f.name,folder=str(f));write(f/'job.json',tb);jobs.append(dict(id=f.name,tag='qwen36',benchmark='terminalbench',variant='base',phase='full',kind='formal',priority=0,seed=111,folder=str(f),spec=str(f/'job.json'),runner='run_experiment_job_round509.py',planned=len(tb['tasks']),tasks=tb['tasks']))
# Restart only unfinished Qwen ablations. Original component ablations already
# complete under the user's <=3 missing-as-zero rule are reused unchanged.
for file in [A/'automation_ablations_round499_20261102/jobs/untyped_error_recovery/job.json',A/'experiment_completion_round480_20261101/tb_jobs/qwen35_ablate_tb_no_adaptive404/job.json']:
 j=read(file);j.update(endpoints=models['qwen35']['endpoints'],endpoint=models['qwen35']['endpoints'][0]);j['concurrency']=8 if j['benchmark']=='automationbench' else 4
 write(file,j);jobs.append(dict(id=j['id'],tag='qwen35',benchmark=j['benchmark'],variant='ablation',phase='full',kind='ablation',priority=0,seed=111,folder=str(file.parent),spec=str(file),runner='run_parallel_ablation_round500.py' if j['benchmark']=='automationbench' else 'run_completion_tb_round480.py',planned=len(j['tasks']),tasks=j['tasks']))
# Preserve fixed task splits. New variants cannot select their own task subset.
auto_phases=read(A/'automation_glm_tuning_round503_20261103/registration.json')['phases'];sknames=sorted(skills_tasks);random.Random(509).shuffle(sknames);skill_phases={'pilot':sknames[:24],'confirmation':sknames[24:48],'remaining':sknames[48:]}
auto_recipes={
 'cool_action04':dict(thought_anchor=.7,action_anchor=.4,thought_presence_anchor=.05,precision=.3,delta=.3,presence=.15,window=1),
 'warm_reason08':dict(thought_anchor=.8,action_anchor=.5,thought_presence_anchor=.05,precision=.4,delta=.45,presence=.25,window=2),
 'cool_action03':dict(thought_anchor=.7,action_anchor=.3,thought_presence_anchor=0.,precision=.3,delta=.45,presence=.25,window=1),
 'long_recovery':dict(thought_anchor=.65,action_anchor=.45,thought_presence_anchor=0.,precision=.4,delta=.6,presence=.2,window=3),
 'precision03_short':dict(thought_anchor=.6,action_anchor=.6,thought_presence_anchor=0.,precision=.3,delta=.6,presence=.2,window=1),
 'precision05_short':dict(thought_anchor=.6,action_anchor=.6,thought_presence_anchor=0.,precision=.5,delta=.4,presence=.15,window=1),
 'reason09_action04':dict(thought_anchor=.9,action_anchor=.4,thought_presence_anchor=.05,precision=.3,delta=.3,presence=.2,window=2),
 'reason07_no_clean_penalty':dict(thought_anchor=.7,action_anchor=.5,thought_presence_anchor=0.,precision=.4,delta=.6,presence=.2,window=1)}
skill_recipes={
 'phase07_04':dict(thought_anchor=.7,action_anchor=.4,delta=.4,presence=.2,window=2,precision=.3),
 'phase08_05':dict(thought_anchor=.8,action_anchor=.5,delta=.3,presence=.15,window=1,precision=.4),
 'pulse_recovery':dict(thought_anchor=.6,action_anchor=.6,delta=.8,presence=.5,window=1,precision=.3),
 'coupled_recovery':dict(thought_anchor=.6,action_anchor=.6,delta=.6,presence=.3,window=2,precision=.4,action_cooling=.2),
 'long_low_presence':dict(thought_anchor=.6,action_anchor=.5,delta=.4,presence=.1,window=3,precision=.3),
 'phase09_06':dict(thought_anchor=.9,action_anchor=.6,delta=.3,presence=.3,window=1,precision=.4),
 'precision_stable':dict(thought_anchor=.6,action_anchor=.4,delta=.2,presence=.15,window=1,precision=.2),
 'phase08_coupled':dict(thought_anchor=.8,action_anchor=.5,delta=.4,presence=.3,window=2,precision=.3,action_cooling=.15)}
for tag in models:
 for bench,recipes,phases in [('automationbench',auto_recipes,auto_phases),('skillsbench',skill_recipes,skill_phases)]:
  for variant,c in recipes.items():
   for phase,ts in phases.items():add(tag,bench,variant,phase,ts,config=dict(CONFIGS['auto_typed_balanced_p2468'],**c) if bench=='automationbench' else c)
# Extra seeds are last, on the declared main method and matching Base controls.
for seed in (777,2027):
 for tag in models:
  for bench,tasks in [('automationbench',auto_tasks),('skillsbench',skills_tasks)]:
   for variant in ('base','main'):add(tag,bench,variant,'full',tasks,seed=seed,kind='extra_seed',priority=3)
reused={'qwen36_TB_main':str(A/'qwen36_tb21_main_round443_20261031/jobs/terminalbench_main_tb404_s111'),'qwen36_Claw_Base_main':'Full40 scenarios and252 rounds including validated remote-Gemma audio already complete; retained unchanged.'}
reg=dict(start_epoch=started,deadline_epoch=deadline,duration_hours=39,deadline_beijing=datetime.fromtimestamp(deadline,timezone(timedelta(hours=8))).isoformat(),models=models,jobs=jobs,auto_phases=auto_phases,skills_phases=skill_phases,automation_recipes=auto_recipes,skills_recipes=skill_recipes,reused=reused,priority='Qwen3.6 Base/main and Qwen3.5 missing ablations first; then Skills/Auto candidates on all three models; additional seeds only after required work.',protocol='Retain first valid outcomes including zeros. No hidden grader feedback, extra prompts, auxiliary model, reward-based retries or automatic replacement of the formal main. Same tasks and budgets. Parameter candidates use public feedback and phase anchors; action_cooling variants are separately tagged controller extensions. Pilot and disjoint confirmation required before completing promising candidates. Existing GLM/Qwen tasks adopted without interruption. Dedicated supervisors reap only their own process trees. Stop campaign experiments at39h, preserve results and model services.')
write(D/'registration.json',reg);print(json.dumps(dict(directory=str(D),deadline_beijing=reg['deadline_beijing'],jobs=len(jobs),formal_jobs=5,qwen35_missing_ablations=2,candidates_per_model_per_benchmark=8,extra_seed_jobs=24)))
