"""Read shared experiment outputs; no queue or result mutations."""
import csv,json,datetime
from pathlib import Path
ROOT=Path('/cpfs01/pnx/power_agent');OUT=ROOT/'artifacts/experiment_inventory_round406_20261029'
def read(p):
 p=Path(p);return json.loads(p.read_text()) if p.exists() else {}
records=[]
tasks=set(read(ROOT/'artifacts/progress_confirmation_round375_20261025/plan.json')['skills_jobs'][0]['tasks'])
def terminal(model,label,folder,planned=89):
 p=Path(folder)/'terminal_scores.json';d=read(p)
 scores=d.get('scores',{});n=d.get('valid',len(scores));passed=d.get('passed',sum(scores.values()))
 r=dict(model=model,benchmark='TerminalBench2.1',method=label,valid=n,planned=planned,score=passed/n if n else None,passed=passed,source=str(p),task_scores=scores)
 records.append(r);return r

def skills(model,label,folders,arm='thought05',planned=81):
 vals={};phases={}
 for folder in folders:
  for row in read(Path(folder)/'manifest.json').get('rows',[]):
   if row.get('arm')!=arm or (planned==81 and row['task'] not in tasks):continue
   phases[row['task']]=row.get('phase')
   if row.get('valid') and isinstance(row.get('reward'),(int,float)):vals[row['task']]=row['reward']
 r=dict(model=model,benchmark='SkillsBench',method=label,valid=len(vals),planned=planned,score=sum(vals.values())/len(vals) if vals else None,passed=sum(v==1 for v in vals.values()),source=[str(Path(f)/'manifest.json') for f in folders],task_scores=vals,invalid_terminal=sum(v in ['terminal','infrastructure_error'] and k not in vals for k,v in phases.items()))
 records.append(r);return r

def claw(model,label,folders):
 scenarios={}
 for folder in folders:
  for s in read(Path(folder)/'report.json').get('scenarios',[]):scenarios[s['scenario_id']]=s
 vals=list(scenarios.values());n=len(vals);passed=sum(s['rounds_passed'] for s in vals);rounds=sum(s['rounds_total'] for s in vals)
 metrics=['tool_permission_score','readonly_subagent_score','workspace_permission_score','model_choice_score']
 management=sum(sum(s['metrics'].get(k,0) for k in metrics)/4 for s in vals)/n if n else None
 r=dict(model=model,benchmark='ClawArena',method=label,valid=n,planned=19,score=(passed/rounds)*management if rounds else None,passed=passed,rounds=rounds,tcr=passed/rounds if rounds else None,metric='SMS_paper = TCR * mean(TPP, ROC, WPP, MCA)',source=[str(Path(f)/'report.json') for f in folders])
 records.append(r);return r
old=read(ROOT/'artifacts/experiment_inventory_round399_20261027/inventory.json')
keep={'fixed_explore','fixed_t080_p050','typed_adaptive_stall','ablate_error_types','ablate_adaptive_strength','ablate_precision_action','typed_no_loop','base'}
for r in old['records']:
 if r['model']!='Qwen3.5' or r['policy'] not in keep or r.get('scope')=='小规模探索':continue
 p=Path(r['source']);label=r['policy']
 if r['benchmark']=='TerminalBench2.1':terminal('Qwen3.5',label,p.parent)
 elif r['benchmark']=='SkillsBench':skills('Qwen3.5',label,[p.parent],arm='base' if label=='base' else 'thought05')
 else:
  d=read(p);item=next(x for x in d['profiles'] if x['profile']==r['experiment']);s=item['score']
  records.append(dict(model='Qwen3.5',benchmark='ClawArena',method=label,valid=item['valid'],planned=19,score=s['sms'],passed=s['passed'],rounds=s['rounds'],tcr=s['tcr'],source=str(p)))
claw('Qwen3.5','original_base314',[ROOT/'artifacts/clawarena_team_paired_round314_20261019/base'])
claw('Qwen3.5','fixed_base326',[ROOT/'artifacts/research_supplement_round326_20261021/jobs/01_clawarena_fixed_base_s111'])
glm=ROOT/'artifacts/glm_baselines_round403_20261027/jobs'
terminal('GLM5.3','base',glm/'terminalbench_fixed_base_s111')
terminal('GLM5.3','typed_adaptive_stall',ROOT/'artifacts/glm53_terminal_round393_20261027/typed_adaptive_stall_s111')
for policy in ['fixed_base','typed_adaptive_stall']:
 skills('GLM5.3',policy,[glm/f'skillsbench_{policy}_s111'])
 claw('GLM5.3',policy,[glm/f'clawarena_{policy}_s111'])
paper=ROOT/'artifacts/paper_baselines_round402_20261027/jobs'
for policy in ['sentry_author','gwa_author','sentinel_author']:
 terminal('Qwen3.5',policy,paper/f'terminalbench_{policy}_s111')
 folders=[paper/f'skillsbench_{policy}_s111']
 if policy=='sentry_author':folders=[folders[0]/f'stream{i}' for i in [0,1]]
 skills('Qwen3.5',policy,folders)
 folders=[paper/f'clawarena_{policy}_s111']
 if policy=='sentry_author':folders=[folders[0]/f'stream{i}' for i in [0,1]]
 claw('Qwen3.5',policy,folders)
allocation=read(ROOT/'artifacts/main_ablation_round404_20261027/allocation.json')
for job in allocation['jobs']:
 if job['priority']!='ablation':continue
 folder=ROOT/'artifacts/main_ablation_round404_20261027'/job['role']/'campaign/jobs'/job['id']
 if job['benchmark']=='terminalbench':terminal('Qwen3.5',job['policy'],folder)
 elif job['benchmark']=='skillsbench':skills('Qwen3.5',job['policy'],[folder])
 else:claw('Qwen3.5',job['policy'],[folder])
for r in records:r['complete']=r['valid']==r['planned']
paired=[]
def compare(model,bench,base,method):
 a=next(r for r in records if (r['model'],r['benchmark'],r['method'])==(model,bench,base));b=next(r for r in records if (r['model'],r['benchmark'],r['method'])==(model,bench,method))
 x=a.get('task_scores',{});y=b.get('task_scores',{});keys=x.keys()&y.keys()
 if keys:paired.append(dict(model=model,benchmark=bench,n=len(keys),base_mean=sum(x[k] for k in keys)/len(keys),method_mean=sum(y[k] for k in keys)/len(keys),base_passed=sum(x[k]==1 for k in keys),method_passed=sum(y[k]==1 for k in keys)))
compare('Qwen3.5','SkillsBench','base','ablate_error_types')
compare('GLM5.3','SkillsBench','fixed_base','typed_adaptive_stall')
compare('GLM5.3','TerminalBench2.1','base','typed_adaptive_stall')
OUT.mkdir(exist_ok=True)
report=dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(),records=records,paired=paired)
(OUT/'inventory.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
with (OUT/'all_experiments.csv').open('w') as f:
 keys=['model','benchmark','method','valid','planned','score','passed','rounds','tcr','complete','source'];w=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore');w.writeheader();w.writerows(records)
for r in records:print(r['model'],r['benchmark'],r['method'],f"{r['valid']}/{r['planned']}",'score',r['score'],'passed',r.get('passed'))
print('PAIRED',json.dumps(paired))
