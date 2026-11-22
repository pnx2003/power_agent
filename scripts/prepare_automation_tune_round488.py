"""Fixed mean-reward search with model-specific small sampling revisions."""
import copy,json,random,time,collections
from pathlib import Path
from power_agent.automationbench_feedback_round488 import RECIPES
ROOT=Path('/cpfs01/pnx/power_agent');A=ROOT/'artifacts';RUN=A/'automation_tune_round488_20261102';RUN.mkdir(exist_ok=True)
if (RUN/'registration.json').exists():raise SystemExit('Already registered')
old=A/'experiment_completion_round480_20261101';canonical=[x['name'] for x in json.loads((A/'automationbench_search_round468_20261101/inventory.json').read_text())['tasks']]
prior=json.loads((A/'automation_tune_round485_20261102/registration.json').read_text());excluded=set(prior['phases']['pilot'])|set(prior['phases']['confirmation'])
def scores(folder):
 vals={}
 for p in sorted(folder.glob('attempt*.completed.jsonl')):
  for line in p.open():
   if not line.endswith('\n'):continue
   x=json.loads(line);i=x.get('info') or {};i=json.loads(i) if isinstance(i,str) else i
   if not x.get('error') and not (x.get('_debug') or {}).get('errors') and i.get('task_name'):vals.setdefault(i['task_name'],float(x['reward']))
 return vals
base=scores(old/'jobs/glm_automationbench_fixed_base_s111_native');main=scores(old/'jobs/glm_automationbench_auto_typed_balanced_p2468_s111');shared=set(base)&set(main);phases={};domains={}
for tag in ['qwen35','glm']:
 pool=set(canonical) if tag=='qwen35' else shared
 available=collections.defaultdict(list)
 for task in sorted(pool-excluded):available[task.split('.')[0]].append(task)
 eligible=[d for d in ['sales','marketing','operations','support','finance','hr'] if len(available[d])>=12];count=4 if tag=='qwen35' else 6
 lists={}
 for d in eligible:random.Random(488).shuffle(available[d]);lists[d]=available[d]
 pilot=[lists[d][i] for i in range(count) for d in eligible];confirmation=[lists[d][count+i] for i in range(count) for d in eligible]
 phases[tag]=dict(pilot=pilot,confirmation=confirmation,remaining=[t for t in canonical if t not in set(pilot+confirmation)]);domains[tag]=eligible
 assert not(set(pilot)&set(confirmation)) and set(pilot+confirmation+phases[tag]['remaining'])==set(canonical)
jobs=[]
for tag in ['qwen35','glm']:
 original=A/'automation_tune_round485_20261102/sources'/tag/'gateway_source';source=RUN/'sources'/tag/'gateway_source'
 for package in ['scripts','power_agent']:
  dest=source/package;dest.mkdir(parents=True,exist_ok=True)
  for p in (original/package).iterdir():
   if p.name=='__pycache__':continue
   q=dest/p.name
   if package=='scripts' and p.name=='clawarena_paired_proxy_round307.py':q.write_text(p.read_text().replace('power_agent.automationbench_recovery_round485','power_agent.automationbench_feedback_round488'))
   else:q.symlink_to(p)
 template=old/'jobs'/('qwen35_automationbench_auto_typed_balanced_p2468_no_loop_s111' if tag=='qwen35' else 'glm_automationbench_auto_typed_balanced_p2468_s111')/'job.json';j=json.loads(template.read_text())
 for name,config in RECIPES.items():
  if (tag=='qwen35' and not name.startswith('qwen_')) or(tag=='glm' and not name.startswith('glm_')):continue
  for phase,tasks in phases[tag].items():
   f=RUN/'jobs'/f'{name}_{phase}_s111';f.mkdir(parents=True,exist_ok=True);spec=copy.deepcopy(j);spec.update(id=f.name,folder=str(f),source=str(source),tasks=tasks,seed_tasks=canonical,policy='auto_typed_balanced_p2468',automation488=config,automation468={},shared_physical_slots=False,concurrency=3 if tag=='qwen35' else 4,reused={},port=39300+len(jobs))
   # The adapter hook uses the existing opt-in branch while all actual parameters come from this frozen recipe.
   spec['automation468']={'enabled488':True}
   (f/'job.json').write_text(json.dumps(spec,indent=2));jobs.append(dict(id=f.name,model=tag,variant=name,phase=phase,folder=str(f),spec=str(f/'job.json'),planned=len(tasks)))
reg=dict(at=time.time(),seed=111,jobs=jobs,phases=phases,screening_domains=domains,canonical_tasks=canonical,glm_reference_coverage_at_registration=len(shared),scope='AutomationBench only; per-model mean-reward search',selection='Choose by paired mean reward, report strict successes separately. Freeze pilot and independent confirmation before launching. Qwen screening spans all six domains; GLM screening uses shared available reference tasks, without filtering by their score. Full evaluation always uses all 600 tasks.',budget=dict(max_steps=50,max_reply_tokens=65536,context_tokens=262144))
(RUN/'registration.json').write_text(json.dumps(reg,indent=2));print(json.dumps(dict(domains=domains,phases={m:{p:len(t) for p,t in v.items()} for m,v in phases.items()},jobs=[(j['id'],j['planned']) for j in jobs]),indent=2))
