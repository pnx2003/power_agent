"""Queue the next fixed parameter grid inside Qwen's existing search window."""
import copy,json,random,time
from pathlib import Path
from power_agent.automationbench_feedback_round468 import CONFIGS
R=Path('/cpfs01/pnx/power_agent');D=R/'artifacts/qwen_dual_search_round506_20261103';D.mkdir(exist_ok=True)
if (D/'registration.json').exists():raise SystemExit('Already registered.')
old=json.loads((R/'artifacts/automation_qwen_tuning_round504_20261103/registration.json').read_text());deadline=old['deadline_epoch'];assert deadline>time.time();base=CONFIGS['auto_typed_balanced_p2468']
auto={
 'thought08_action04':dict(base,thought_anchor=.8,action_anchor=.4,thought_presence_anchor=.1,delta=.35,presence=.35,window=1),
 'thought04_action04':dict(base,thought_anchor=.4,action_anchor=.4,delta=.4,presence=.3),
 'thought07_action05':dict(base,thought_anchor=.7,action_anchor=.5,thought_presence_anchor=.05,precision=.3),
 'search_streak2':dict(base,search_streak=2,delta=.45,presence=.4,window=2),
 'search_streak3':dict(base,search_streak=3,delta=.6,presence=.5,window=2),
 'search_streak4':dict(base,search_streak=4,delta=.6,presence=.4,window=1),
}
skills={
 'anchor_cautious':dict(delta=.2,presence=.15,window=1,precision=.4),
 'anchor_balanced':dict(delta=.4,presence=.3,window=2,precision=.4),
 'anchor_precision':dict(delta=.3,presence=.2,window=1,precision=.3),
 'anchor_stronger':dict(delta=.6,presence=.5,window=2,precision=.4),
 'anchor_longer':dict(delta=.3,presence=.15,window=3,precision=.4),
 'anchor_precision05':dict(delta=.3,presence=.2,window=1,precision=.5),
}
jobs=[];atemplate=json.loads(Path(next(j['spec'] for j in old['jobs'] if j['phase']=='pilot')).read_text());aphases=old['phases']
# Skills splits are fixed without inspecting candidate or control scores.
template=json.loads((R/'artifacts/glm_joint_tuning_round505_20261103/skills/jobs/glm_anchor_cautious_pilot_s111/job.json').read_text());canonical=template['seed_tasks'];names=sorted(canonical);random.Random(506).shuffle(names);sphases=dict(pilot=names[:24],confirmation=names[24:48],remaining=names[48:]);S=D/'skills';S.mkdir(exist_ok=True)
for name in ['assets','skills_template.json']:
 (S/name).symlink_to(R/'artifacts/glm_joint_tuning_round505_20261103/skills'/name)
for variant,c in auto.items():
 for phase,ts in aphases.items():
  f=D/'automation'/f'qwen35_{variant}_{phase}_s111';f.mkdir(parents=True,exist_ok=True);j=copy.deepcopy(atemplate);j.pop('tuning504',None);j.update(id=f.name,folder=str(f),tasks=ts,automation468=c,tuning506=True,concurrency=8,port=42000+len(jobs));(f/'job.json').write_text(json.dumps(j,indent=2));jobs.append(dict(id=f.name,benchmark='automation',variant=variant,phase=phase,planned=len(ts),folder=str(f),spec=str(f/'job.json'),runner='run_automation_qwen_round506.py'))
for variant,c in skills.items():
 for phase,ts in sphases.items():
  f=S/'jobs'/f'qwen35_{variant}_{phase}_s111';f.mkdir(parents=True,exist_ok=True);j=copy.deepcopy(template);j.update(id=f.name,folder=str(f),model='Qwen3.5-35B-A3B',served_model='Qwen/Qwen3.5-35B-A3B',endpoint='http://109.22.117.207:18600',endpoints=['http://109.22.117.207:18600','http://109.22.128.141:18600'],tasks=ts,seed_tasks=canonical,skills505=c,concurrency=4,port=42000+len(jobs),skills_template_path=str(S/'skills_template.json'),gateway_script=str(R/'scripts/skills_qwen_gateway_round506.py'));j['progress_profile']['window']=c['window'];(f/'job.json').write_text(json.dumps(j,indent=2));jobs.append(dict(id=f.name,benchmark='skills',variant=variant,phase=phase,planned=len(ts),folder=str(f),spec=str(f/'job.json'),runner='run_skills_qwen_tuning_round506.py'))
sentry=[]
for i in [0,1]:
 f=R/f'artifacts/paper_skills_round458_20261101/baseline/jobs/skillsbench_sentry_author_stream{i}';sentry.append(dict(id=f.name,folder=str(f),spec=str(f/'job.json'),runner='run_paper_repair_round458.py',benchmark='sentry',planned=41 if i==0 else 40))
reg=dict(start_epoch=time.time(),deadline_epoch=deadline,original_window_preserved=True,automation_phases=aphases,skills_phases=sphases,automation_recipes=auto,skills_recipes=skills,jobs=jobs,sentry_jobs=sentry,pilot_parallelism=dict(automation=2,skills=2),protocol='Continue successive registered candidates after unsuccessful pilots, until grid exhausted or original Qwen504 deadline. Qwen shared12 physical requests/host. Auto phase calibration and explicit public api_search-only streak feedback; no extra prompts/model/verifier. Search-streak variant is a controller extension, tracked separately from parameter-only recipes. Skills must beat Base/FCD/five existing ablations on matched pilot and disjoint confirmation before remaining33; Auto compares Base/FCD/Sentry on pilot48 and confirmation48 before remaining504. Preserve valid results and both Sentry serial stream playbooks. Do not stop GLM jobs.')
(D/'registration.json').write_text(json.dumps(reg,indent=2));print(json.dumps(dict(root=str(D),auto_candidates=len(auto),skills_candidates=len(skills),sentry_resume_tasks=35,deadline_epoch=deadline)))
