"""Register Qwen3.5 parameter tuning with fixed Sentry comparisons."""
import copy,json,random,time
from pathlib import Path
from power_agent.automationbench_feedback_round468 import CONFIGS
R=Path('/cpfs01/pnx/power_agent');D=R/'artifacts/automation_qwen_tuning_round504_20261103';D.mkdir(exist_ok=True)
if (D/'registration.json').exists():raise SystemExit('Already registered; preserve split and deadline.')
base=CONFIGS['auto_typed_balanced_p2468'];recipes={
 'precision_short':dict(base,precision=.4,window=1),
 'recovery_diversity':dict(base,precision=.4,presence=.8),
 'thought_diversity':dict(base,precision=.4,nominal_thought_presence=.3),
}
template=json.loads((R/'artifacts/automation_main_local_round490_20261102/jobs/qwen_main_stronger_pilot_s111/job.json').read_text());canonical=template['seed_tasks'];domains=sorted({n.split('.')[0] for n in canonical});parts={p:[] for p in ['pilot','confirmation','remaining']};shuffled={}
for domain in domains:
 names=sorted(n for n in canonical if n.startswith(domain+'.'));random.Random(504).shuffle(names);shuffled[domain]=names
for phase,lo,hi in [('pilot',0,8),('confirmation',8,16),('remaining',16,100)]:
 for i in range(lo,hi):
  for domain in domains:parts[phase].append(shuffled[domain][i])
assert len(set(sum(parts.values(),[])))==600
jobs=[]
for variant,config in recipes.items():
 for phase,tasks in parts.items():
  f=D/'jobs'/f'qwen35_{variant}_{phase}_s111';f.mkdir(parents=True,exist_ok=True);j=copy.deepcopy(template);j.pop('main_local490',None);j.update(id=f.name,folder=str(f),tasks=tasks,automation468=config,tuning504=True,concurrency=8,port=41500+len(jobs),prior_sources=[],reused={})
  (f/'job.json').write_text(json.dumps(j,indent=2));jobs.append(dict(id=f.name,variant=variant,phase=phase,planned=len(tasks),folder=str(f),spec=str(f/'job.json')))
start=time.time();reg=dict(start_epoch=start,deadline_epoch=start+15*3600,duration_hours=15,model='Qwen/Qwen3.5-35B-A3B',seed=111,phases=parts,recipes=recipes,anchor=base,jobs=jobs,protocol='Original feedback controller with explicit parameter calibration; thought_diversity also changes clean thought presence from0 to.3, never clean action. No components disabled. Domain-stratified48 pilot/48 disjoint confirmation/504 remaining, fixed without rewards. Reuse first-valid Base/FCD/Sentry controls. Require separate pilot and confirmation superiority over all3 same-task controls before remaining504. No automatic primary replacement. New15h supplementary window; GLM experiments and model services preserved.')
(D/'registration.json').write_text(json.dumps(reg,indent=2));print(json.dumps(dict(directory=str(D),phase_sizes={k:len(v) for k,v in parts.items()},recipes=recipes)))
