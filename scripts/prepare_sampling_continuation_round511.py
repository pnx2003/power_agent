"""Register feedback refinements and accept new workers only after model identity checks."""
import copy,json,time
from pathlib import Path
R=Path('/cpfs01/pnx/power_agent');A=R/'artifacts';OLD=A/'exploration_window_round509_20261103';D=A/'sampling_continuation_round511_20261105';D.mkdir(exist_ok=True)
def read(p):return json.loads(Path(p).read_text())
if (D/'registration.json').exists():raise SystemExit('Already registered')
old=read(OLD/'registration.json');jobs=[]
skills={
 'coupled_mild':dict(delta=.3,presence=.15,window=1,precision=.4,action_cooling=.15),
 'coupled_cool_action':dict(thought_anchor=.6,action_anchor=.5,delta=.6,presence=.3,window=2,precision=.3,action_cooling=.2),
 'action_stall3':dict(delta=.6,presence=.3,window=2,precision=.4,action_cooling=.2,action_repeat_threshold=3),
 'action_stall2_mild':dict(delta=.4,presence=.2,window=1,precision=.3,action_cooling=.15,action_repeat_threshold=2),
 'late_cooling':dict(delta=.6,presence=.2,window=2,precision=.3,action_cooling=.2,late_after=12,late_cooling=.15),
 'typed_coupled':dict(delta=.6,presence=.3,window=2,precision=.3,action_cooling=.2,feedback_mode='typed')}
auto={
 'action_stall3':dict(thought_anchor=.7,action_anchor=.5,thought_presence_anchor=.05,delta=.6,presence=.2,window=2,precision=.3,action_cooling=.15,action_repeat_threshold=3),
 'action_stall2':dict(thought_anchor=.6,action_anchor=.5,thought_presence_anchor=0.,delta=.4,presence=.2,window=1,precision=.3,action_cooling=.2,action_repeat_threshold=2),
 'coupled_precision':dict(thought_anchor=.9,action_anchor=.4,thought_presence_anchor=.05,delta=.3,presence=.2,window=2,precision=.3,action_cooling=.2),
 'late_cooling':dict(thought_anchor=.7,action_anchor=.5,thought_presence_anchor=0.,delta=.6,presence=.2,window=1,precision=.4,late_after=16,late_cooling=.15)}
for tag in ['glm','qwen36','qwen35']:
 for bench,recipes,phases in [('skillsbench',skills,old['skills_phases']),('automationbench',auto,old['auto_phases'])]:
  template=read(next(j['spec'] for j in old['jobs'] if j['tag']==tag and j['benchmark']==bench and j['kind']=='search'))
  for variant,c in recipes.items():
   for phase,tasks in phases.items():
    f=D/'jobs'/f'{tag}_{bench}_{variant}_{phase}_s111';f.mkdir(parents=True,exist_ok=True);spec=copy.deepcopy(template)
    spec.update(id=f.name,folder=str(f),tasks=tasks,gateway_script=str(R/'scripts/experiment_gateway_round511.py'),concurrency=4 if bench=='skillsbench' or tag!='glm' else 8,environment_preparation_limit=4)
    # Port0 is resolved under the remote queue's launch lock.
    spec['port']=0
    if bench=='skillsbench':
     spec['skills509']=c;spec['progress_profile'].update(thought_temperature=.6,action_temperature=.6,thought_presence=0.,action_presence=0.,window=c['window'],feedback_mode=c.get('feedback_mode','expanded'))
    else:spec['automation468']=dict(template['automation468'],**c);spec['gateway511']=True
    (f/'job.json').write_text(json.dumps(spec,indent=2));jobs.append(dict(id=f.name,tag=tag,benchmark=bench,variant=variant,phase=phase,folder=str(f),spec=str(f/'job.json'),runner='run_continuation_job_round511.py',planned=len(tasks),tasks=tasks))
reg=dict(at=time.time(),deadline_epoch=old['deadline_epoch'],jobs=jobs,skills_recipes=skills,automation_recipes=auto,models=old['models'],new_hosts=['109.22.128.168','109.22.128.147'],protocol='Public executed-action identity stalls, feedback-coupled stable action decoding, and late-stage temperature calibration. No prompts/tools/verifiers/budgets changed. All are separate development candidates; first valid outcomes retained. Existing fixed24/24/33 and48/48/504 splits reused; within-candidate confirmation is disjoint, not claimed to be a never-before-used study holdout. Full continuation requires improved matched mean and no fewer full successes over Base and original main. Original evaluations stay running. New hosts must report an explicit allowed model identity before any inference routing.')
(D/'registration.json').write_text(json.dumps(reg,indent=2));print(json.dumps(dict(directory=str(D),candidates=30,jobs=len(jobs),new_hosts=reg['new_hosts'],deadline_epoch=reg['deadline_epoch'])))
