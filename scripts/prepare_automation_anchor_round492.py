"""Register unchanged-controller anchor calibration and a diagnostic sampler control."""
import copy,json,time
from pathlib import Path
from power_agent.automationbench_anchor_round492 import RECIPES
R=Path('/cpfs01/pnx/power_agent');D=R/'artifacts/automation_anchor_round492_20261102';D.mkdir(exist_ok=True)
if (D/'registration.json').exists():raise SystemExit('Already registered')
prior=json.loads((R/'artifacts/automation_main_local_round490_20261102/registration.json').read_text());jobs=[]
for m in ('qwen35','glm'):
 template=next(j for j in prior['jobs'] if j['model']==m and j['phase']=='pilot');base=json.loads(Path(template['spec']).read_text())
 for name,config in RECIPES.items():
  if (m=='qwen35')!=name.startswith('qwen_'):continue
  phases={'pilot':prior['phases'][m]['pilot']} if name.endswith('control') else prior['phases'][m]
  for phase,tasks in phases.items():
   f=D/'jobs'/f'{name}_{phase}_s111';f.mkdir(parents=True,exist_ok=True);j=copy.deepcopy(base)
   j.update(id=f.name,folder=str(f),tasks=tasks,port=39900+len(jobs),automation468=config,anchor492=True,concurrency=3 if m=='qwen35' else 4)
   (f/'job.json').write_text(json.dumps(j,indent=2));jobs.append(dict(id=f.name,model=m,variant=name,phase=phase,planned=len(tasks),folder=str(f),spec=str(f/'job.json'),diagnostic=name.endswith('control')))
reg=dict(prior,at=time.time(),jobs=jobs,recipes=RECIPES,target='Same-task mean above Sentry with original FCD triggers, feedback state and strength recurrence. Diagnostic wide sampler is excluded from main-method selection.',motivation='Matched audit491: 61/486 main episodes exhaust 65536 tokens without closing thought, versus zero Sentry. Isolate nominal sampling before increasing post-error recovery.')
(D/'registration.json').write_text(json.dumps(reg,indent=2))
s=(R/'scripts/automation_main_gateway_round490.py').read_text().replace("job.get('main_local490')","job.get('anchor492')")
s=s.replace("source=source.replace('core,transport",'''source=source.replace('from power_agent.automationbench_feedback_round468 import Adapter','from power_agent.automationbench_anchor_round492 import Adapter')
source=source.replace('core,transport''')
(R/'scripts/automation_anchor_gateway_round492.py').write_text(s)
s=(R/'scripts/run_automation_main_round490.py').read_text().replace("j.get('main_local490')","j.get('anchor492')").replace('automation_main_gateway_round490','automation_anchor_gateway_round492')
(R/'scripts/run_automation_anchor_round492.py').write_text(s)
s=(R/'scripts/queue_automation_main_round490.py').read_text().replace('automation_main_local_round490_20261102','automation_anchor_round492_20261102').replace('run_automation_main_round490.py','run_automation_anchor_round492.py')
s=s.replace("eligible=[j for j in pilot if all(","eligible=[j for j in pilot if not j.get('diagnostic') and all(")
(R/'scripts/queue_automation_anchor_round492.py').write_text(s)
print('Registered',len(jobs),'jobs with fixed pilot/confirmation/600-task seed ordinals.')
