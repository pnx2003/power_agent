"""Register a new parameter-only search around the original GLM method."""
import copy,json,random,time
from pathlib import Path
from power_agent.automationbench_feedback_round468 import CONFIGS
R=Path('/cpfs01/pnx/power_agent');D=R/'artifacts/automation_glm_tuning_round503_20261103';D.mkdir(exist_ok=True)
if (D/'registration.json').exists():raise SystemExit('Already registered; preserve existing task split and deadline.')
base=CONFIGS['auto_typed_balanced_p2468'];recipes={
 'precision_relaxed':dict(base,precision=.4),
 'short_recovery':dict(base,precision=.4,window=1),
 'moderate_short':dict(base,precision=.4,window=1,delta=.6,presence=.2),
}
template=json.loads((R/'artifacts/automation_main_local_round490_20261102/jobs/glm_main_stronger_pilot_s111/job.json').read_text());canonical=template['seed_tasks'];domains=sorted({n.split('.')[0] for n in canonical});parts={p:[] for p in ['pilot','confirmation','remaining']}
shuffled={}
for domain in domains:
 names=sorted(n for n in canonical if n.startswith(domain+'.'));random.Random(503).shuffle(names);shuffled[domain]=names
for phase,lo,hi in [('pilot',0,8),('confirmation',8,16),('remaining',16,100)]:
 for i in range(lo,hi):
  for domain in domains:parts[phase].append(shuffled[domain][i])
assert len(set(sum(parts.values(),[])))==600
jobs=[]
for variant,config in recipes.items():
 for phase,tasks in parts.items():
  f=D/'jobs'/f'glm_{variant}_{phase}_s111';f.mkdir(parents=True,exist_ok=True);j=copy.deepcopy(template);j.pop('main_local490',None);j.update(id=f.name,folder=str(f),tasks=tasks,automation468=config,tuning503=True,concurrency=8,port=41300+len(jobs),prior_sources=[],reused={})
  (f/'job.json').write_text(json.dumps(j,indent=2));jobs.append(dict(id=f.name,variant=variant,phase=phase,planned=len(tasks),folder=str(f),spec=str(f/'job.json')))
start=time.time();reg=dict(start_epoch=start,deadline_epoch=start+15*3600,duration_hours=15,model='glm-5-fp8',seed=111,phases=parts,recipes=recipes,anchor=base,jobs=jobs,protocol='Parameter-only original Adapter468; all components retained. Domain-stratified 48 development, 48 disjoint confirmation, 504 remaining. Split fixed without rewards. Reuse existing Base/main first-valid controls. Pilot and independent confirmation must each exceed both same-task controls before the remaining504. No automatic primary replacement or manuscript inclusion of development trials. Stop only this supplementary queue after15h; preserve model services and original formal runs.')
(D/'registration.json').write_text(json.dumps(reg,indent=2));print(json.dumps(dict(directory=str(D),jobs=len(jobs),phase_sizes={k:len(v) for k,v in parts.items()},recipes=recipes)))
