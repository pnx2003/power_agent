"""Freeze a narrow support/temperature calibration using the existing screening rosters."""
import copy,json,time
from pathlib import Path
from power_agent.automationbench_sampling_round489 import RECIPES
ROOT=Path('/cpfs01/pnx/power_agent');A=ROOT/'artifacts';RUN=A/'automation_tune_round489_20261102';RUN.mkdir(exist_ok=True)
if (RUN/'registration.json').exists():raise SystemExit('Already prepared')
prior=json.loads((A/'automation_tune_round488_20261102/registration.json').read_text());jobs=[]
for model in ['qwen35','glm']:
 template=next(j for j in prior['jobs'] if j['model']==model and j['phase']=='pilot');base=json.loads(Path(template['spec']).read_text())
 for name,config in RECIPES.items():
  if (model=='qwen35')!=name.startswith('qwen_'):continue
  for phase,tasks in prior['phases'][model].items():
   f=RUN/'jobs'/f'{name}_{phase}_s111';f.mkdir(parents=True,exist_ok=True);j=copy.deepcopy(base);j.pop('automation488',None);j.update(id=f.name,folder=str(f),tasks=tasks,automation489=config,automation468=dict(enabled489=True),port=39500+len(jobs),concurrency=(6 if model=='qwen35' else 8) if phase=='remaining' else (3 if model=='qwen35' else 4))
   (f/'job.json').write_text(json.dumps(j,indent=2));jobs.append(dict(id=f.name,model=model,variant=name,phase=phase,planned=len(tasks),folder=str(f),spec=str(f/'job.json')))
reg=dict(at=time.time(),jobs=jobs,phases=prior['phases'],canonical_tasks=prior['canonical_tasks'],screening_domains=prior['screening_domains'],scope='AutomationBench only',seed=111,max_active_per_model=1,selection='Sequential candidates per model; rank by paired mean reward, report complete-task success. Independent confirmation precedes remaining full-roster tasks. No per-task candidate selection.',budgets=dict(max_steps=50,max_reply_tokens=65536,context_tokens=262144))
(RUN/'registration.json').write_text(json.dumps(reg,indent=2));print(json.dumps([(j['id'],j['planned']) for j in jobs]))
