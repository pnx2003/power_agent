"""Reuse qualified Auto pilots and register a Base-anchored Skills parameter grid."""
import copy,json,random,time
from pathlib import Path
R=Path('/cpfs01/pnx/power_agent');D=R/'artifacts/glm_joint_tuning_round505_20261103';S=D/'skills';S.mkdir(parents=True,exist_ok=True)
if (D/'registration.json').exists():raise SystemExit('Registration already exists.')
old=R/'artifacts/glm_baselines_round403_20261027'
for name in ['assets','skills_template.json']:
 p=S/name
 if not p.exists():p.symlink_to(old/name)
template=json.loads((old/'jobs/skillsbench_typed_adaptive_stall_s111/job.json').read_text());tasks=template['tasks'];names=sorted(tasks);random.Random(505).shuffle(names);phases=dict(pilot=names[:24],confirmation=names[24:48],remaining=names[48:]);recipes=dict(anchor_cautious=dict(delta=.2,presence=.15,window=1,precision=.4),anchor_balanced=dict(delta=.4,presence=.3,window=2,precision=.4),anchor_precision=dict(delta=.3,presence=.2,window=1,precision=.3));jobs=[]
for variant,c in recipes.items():
 for phase,ts in phases.items():
  f=S/'jobs'/f'glm_{variant}_{phase}_s111';f.mkdir(parents=True,exist_ok=True);j=copy.deepcopy(template);profile=dict(j['progress_profile'],thought_temperature=.6,thought_presence=0.,action_temperature=.6,action_presence=0.,window=c['window'],feedback_mode='typed');j.update(id=f.name,folder=str(f),tasks=ts,seed_tasks=tasks,skills505=c,progress_profile=profile,port=41700+len(jobs),concurrency=4,shared_physical_slots=False,gateway_script=str(R/'scripts/skills_glm_gateway_round505.py'),skills_template_path=str(S/'skills_template.json'))
  (f/'job.json').write_text(json.dumps(j,indent=2));jobs.append(dict(id=f.name,benchmark='skills',variant=variant,phase=phase,planned=len(ts),folder=str(f),spec=str(f/'job.json'),runner='run_skills_glm_tuning_round505.py'))
a=json.loads((R/'artifacts/automation_glm_tuning_round503_20261103/registration.json').read_text());ajobs=[]
for j in a['jobs']:
 if j['variant'] in ['moderate_short','short_recovery']:
  f=Path(j['folder']);ajobs.append(dict(j,benchmark='automation',runner='run_automation_glm_round503.py'))
start=time.time();reg=dict(start_epoch=start,deadline_epoch=start+15*3600,duration_hours=15,skills_phases=phases,skills_recipes=recipes,automation_phases=a['phases'],jobs=jobs+ajobs,target='Improve mean reward over same-task Base, with no reduction in fully correct task count. Original FCD always reported as a separate reference. Pilot + independent confirmation gates before remaining tasks.',reuse='Auto503 pilots reused verbatim, first valid results only. Skills Base/main seed111 reused. Fresh Skills seed111 candidates use original canonical81 task indices and unchanged task/test budgets. Prepared task images via existing image selection. No ablations, auxiliary model, new prompts, hidden feedback or reward-based retry.',original_formal_runs_and_qwen_tuning_preserved=True)
(D/'registration.json').write_text(json.dumps(reg,indent=2));print(json.dumps(dict(directory=str(D),skills_candidates=recipes,skills_phase_sizes={k:len(v) for k,v in phases.items()},reused_auto_pilots=['moderate_short','short_recovery'])))
