from pathlib import Path
import copy,json,time
R=Path('/cpfs01/pnx/power_agent');D=R/'artifacts/automation_main_local_round490_20261102';D.mkdir(exist_ok=True)
from power_agent.automationbench_feedback_round468 import CONFIGS
base=CONFIGS['auto_typed_balanced_p2468']
recipes={
 'qwen_main_stronger':dict(base,delta=.6,presence=.35),
 'qwen_main_longer':dict(base,delta=.45,presence=.25,window=3),
 'qwen_main_gentler':dict(base,delta=.3,presence=.15),
 'glm_main_gentler':dict(base,delta=.3,presence=.15),
 'glm_main_stronger':dict(base,delta=.6,presence=.35),
 'glm_main_longer':dict(base,delta=.45,presence=.25,window=3),
}
old=json.loads((R/'artifacts/automation_tune_round489_20261102/registration.json').read_text());jobs=[]
for model in ('qwen35','glm'):
 template=next(j for j in old['jobs'] if j['model']==model and j['phase']=='pilot');spec=json.loads(Path(template['spec']).read_text())
 for name,config in recipes.items():
  if (model=='qwen35')!=name.startswith('qwen_'):continue
  for phase,tasks in old['phases'][model].items():
   f=D/'jobs'/f'{name}_{phase}_s111';f.mkdir(parents=True,exist_ok=True);j=copy.deepcopy(spec);j.pop('automation489');j['automation468']=config;j['main_local490']=True
   j.update(id=f.name,folder=str(f),tasks=tasks,port=39700+len(jobs),concurrency=6 if model=='qwen35' else 8,prior_sources=[],reused={})
   (f/'job.json').write_text(json.dumps(j,indent=2));jobs.append(dict(id=f.name,model=model,variant=name,phase=phase,planned=len(tasks),folder=str(f),spec=str(f/'job.json')))
reg=dict(old,at=time.time(),jobs=jobs,recipes=recipes,anchor=base,adapter='power_agent.automationbench_feedback_round468.Adapter',selection='Within-original-method local parameter search. Rank pilot mean reward. Require independent confirmation and pooled superiority to original main, and Qwen Sentry, before full continuation; wait for missing matched Sentry controls.',target='AutomationBench mean reward above Sentry; GLM uses same-model main until its Sentry control exists.')
(D/'registration.json').write_text(json.dumps(reg,indent=2))
s=(R/'scripts/automation_tune_gateway_round489.py').read_text();s=s.replace("and job.get('automation489')","and job.get('main_local490')")
a=s.index('a="from power_agent.');b=s.index('source=source.replace("if __name__',a)
s=s[:a]+'''source=source.replace('core,transport=host.core,host.transport',"core,transport=host.core,host.transport\\nhost.names={name:i+1 for i,name in enumerate(JOB['seed_tasks'])}")\n'''+s[b:]
s=s.replace("JOB['automation489']","JOB['automation468']")
(R/'scripts/automation_main_gateway_round490.py').write_text(s)
s=(R/'scripts/run_automation_tune_round489.py').read_text().replace("j.get('automation489')","j.get('main_local490')").replace('automation_tune_gateway_round489','automation_main_gateway_round490')
(R/'scripts/run_automation_main_round490.py').write_text(s)
s=(R/'scripts/queue_automation_tune_round489.py').read_text().replace('automation_tune_round489_20261102','automation_main_local_round490_20261102').replace('run_automation_tune_round489.py','run_automation_main_round490.py')
s=s.replace('read,write,scores,references,comparison','read,write,scores,references as original_references,comparison')
s=s.replace('def main():', '''def references():
 controls=original_references()
 controls['qwen35']['Sentry']=scores(ROOT/'artifacts/experiment_completion_round480_20261101/jobs/qwen35_automationbench_sentry_author_s111')
 return controls

def main():''')
s=s.replace("checks[j['id']]['Base'].get('complete') and checks[j['id']]['Base']['delta']>0","all(checks[j['id']][k].get('complete') for k in ['Base','FCD'])")
s=s.replace("gate=checks[confirm['id']]['Base'].get('complete') and checks[confirm['id']]['Base'].get('delta',0)>0 and all(paired[k].get('complete') and paired[k].get('delta',0)>0 for k in ['Base','FCD'])", "required=['Base','FCD']+(['Sentry'] if model=='qwen35' else [])\n    if not all(paired[k].get('complete') and checks[confirm['id']][k].get('complete') for k in required):\n     decision['stage']='waiting_matched_controls';decision['paired_confirmation']=paired;continue\n    gate=all(checks[confirm['id']][k]['delta']>0 and paired[k]['delta']>0 for k in required)")
(R/'scripts/queue_automation_main_round490.py').write_text(s)
print(json.dumps(dict(directory=str(D),anchor=base,recipes=recipes,jobs=len(jobs)),indent=2))
