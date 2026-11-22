"""Build the manuscript's fixed-policy, complete-evaluation result snapshot."""
import csv,json,math
from collections import defaultdict
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];A=ROOT/'artifacts';OUT=Path(__file__).resolve().parents[1];CELLS={};PENDING={};TASKS=[]
def read(p,default=None):
 p=Path(p)
 return json.loads(p.read_text()) if p.exists() else ({} if default is None else default)
audio=read(A/'experiment_completion_round480_20261101/jobs/qwen35_clawarena_audio_main_claw404_s111/job.json')['all_audio_tasks']
non=read(A/'clawarena_phase_exploration_round367_20261025/plan.json')['all_tasks'];claw_tasks=non+audio
skill_tasks=read(A/'main_method_research_round445_20261031/registration.json')['skills']['canonical_tasks']
tb_tasks=read(A/'main_ablation_round404_20261027/local/campaign/plan.json')['tasks']['terminalbench']
MISSING_POLICY=read(OUT/'data/missing_as_failure_policy.json')
UNDER_REVIEW=read(OUT/'data/results_under_review.json')
MAIN_SELECTION=read(OUT/'data/main_selection.json')
SUPPLEMENTS=read(OUT/'data/supplement_queue.json')
def supplemental(model,bench,method):
 return [str(Path(p).relative_to(A)) if Path(p).is_relative_to(A) else str(p) for p in SUPPLEMENTS.get('sources',{}).get('|'.join([model,bench,method]),[])]
auto_tasks=[x['name'] for x in read(A/'automationbench_search_round468_20261101/inventory.json')['tasks']]
def emit(model,bench,method,values,expected,sources,**extra):
 values={k:dict(v) for k,v in values.items() if k in expected};key='|'.join([model,bench,method]);observed=len(values)
 missing=[t for t in expected if t not in values]
 if key in UNDER_REVIEW:
  PENDING[key]=dict(completed=observed,required=len(expected),sources=list(map(str,sources)),status='under_review',review=UNDER_REVIEW[key]);return
 maximum_missing=MISSING_POLICY['maximum_missing_units']
 if bench=='AutomationBench' and (model=='qwen35' or method in ('Base','FCD')):
  maximum_missing=MISSING_POLICY.get('automation_main_and_comparisons_denominator',maximum_missing)
 if missing and len(missing)<=maximum_missing:
  for task in missing:
   v=dict(score=0.,source=str(OUT/'data/missing_as_failure_policy.json'),observed=False,missing_as_failure=True)
   if bench.startswith('Claw'):
    total=len(read(ROOT/'third_party/ClawArena/ClawArena-Team/data/clawarena-team/scenarios'/task/'questions.json',[]))
    assert total>0
    v.update(passed=0,total=total)
   values[task]=v
 elif missing:
  PENDING[key]=dict(completed=observed,required=len(expected),sources=list(map(str,sources)));return
 n=len(values)
 rewards=[v['score'] for v in values.values()];c=dict(model=model,benchmark=bench,method=method,n=n,passed=sum(v==1 for v in rewards),mean=sum(rewards)/n,sources=list(map(str,sources)),**extra)
 if bench.startswith('Claw'):
  c['passed']=sum(v['passed'] for v in values.values());c['rounds']=sum(v['total'] for v in values.values());c['rate']=c['passed']/c['rounds'];c['mean']=c['rate']
 else:c['rate']=c['passed']/n
 c.update(observed_n=observed,missing_as_failure_n=len(missing),missing_as_failure_tasks=missing,completion_basis='missing_as_failure' if missing else 'observed_full_roster')
 CELLS[key]=c
 for task,v in values.items():TASKS.append(dict(model=model,benchmark=bench,method=method,task=task,**v))
def tb(model,method,folders):
 folders=list(dict.fromkeys([*folders,*supplemental(model,'TB2.1',method)]))
 vals={}
 for f in folders:
  for task,value in read(A/f/'terminal_scores.json').get('scores',{}).items():vals.setdefault(task,dict(score=float(value),source=str(A/f/'terminal_scores.json')))
 emit(model,'TB2.1',method,vals,tb_tasks,[A/f for f in folders])
def skills(model,method,folders,source_arms=None):
 folders=list(dict.fromkeys([*folders,*supplemental(model,'SkillsBench',method)]))
 vals={}
 for f in folders:
  for x in read(A/f/'manifest.json').get('rows',[]):
   if source_arms and f in source_arms and x.get('arm')!=source_arms[f]:continue
   if x.get('valid') and x.get('reward') is not None:vals.setdefault(x['task'],dict(score=float(x['reward']),source=str(A/f/'manifest.json')))
 emit(model,'SkillsBench',method,vals,skill_tasks,[A/f for f in folders])
def report_values(folder,allow):
 p=A/folder;vals={}
 for s in read(p/'report.json').get('scenarios',[]):
  name=s['scenario_id'];expected=len(read(ROOT/'third_party/ClawArena/ClawArena-Team/data/clawarena-team/scenarios'/name/'questions.json',[]))
  if name in allow and s['rounds_total']==expected:vals[name]=dict(score=s['rounds_passed']/s['rounds_total'],passed=s['rounds_passed'],total=s['rounds_total'],source=str(p/'report.json'))
 return vals

def audio_values(model,policy):
 f=f'experiment_completion_round480_20261101/jobs/{model}_clawarena_audio_{policy}_s111';j=read(A/f/'job.json');vals={}
 for name,r in j.get('reused',{}).items():
  if name not in audio:continue
  s=r['scenario'];vals[name]=dict(score=s['rounds_passed']/s['rounds_total'],passed=s['rounds_passed'],total=s['rounds_total'],source=r['source'])
 vals.update(report_values(f,audio));return vals,[A/f]
def claw(model,method,nonfolders=(),audio_policy=None,cases=None):
 additional=supplemental(model,'ClawArena-Team',method)
 nonfolders=list(dict.fromkeys([*nonfolders,*additional]))
 vals={};sources=[]
 for f in nonfolders:
  sources.append(A/f)
  for k,v in report_values(f,non).items():vals.setdefault(k,v)
 if cases:
  f=A/cases;sources.append(f)
  for p in sorted(f.glob('*/selected.json')):
   x=read(p)
   if x.get('valid') and x.get('first_valid'):
    vals[x['scenario']]=dict(score=x['passed']/x['rounds'],passed=x['passed'],total=x['rounds'],source=str(p))
 nonvals=dict(vals)
 if audio_policy:
  av,src=audio_values(model,audio_policy)
  for f in additional:
   for k,v in report_values(f,audio).items():av.setdefault(k,v)
  sources+=src;vals.update(av);emit(model,'ClawAudio',method,av,audio,[*src,*[A/f for f in additional]])
 elif additional:
  av={}
  for f in additional:
   for k,v in report_values(f,audio).items():av.setdefault(k,v)
  vals.update(av);emit(model,'ClawAudio',method,av,audio,[A/f for f in additional])
 emit(model,'ClawNonAudio',method,nonvals,non,sources)
 emit(model,'ClawArena-Team',method,vals,claw_tasks,sources)

def auto(model,method,folder,flat=False):
 folders=[folder] if isinstance(folder,str) else folder;vals={}
 for one in folders:
  f=A/one;d=read(f/'selected_results.json')
  if flat:
   for x in d.get('tasks',[]):vals.setdefault(x['name'],dict(score=float(x['score']),source=str(f/'selected_results.json'),cost={k:x.get(k) for k in ['input_tokens','output_tokens','num_tool_calls','num_model_calls']}))
  else:
   for p in sorted(f.glob('attempt*.completed.jsonl')):
    for line in p.open():
     if not line.endswith('\n'):continue
     x=json.loads(line);info=x.get('info') or {};info=json.loads(info) if isinstance(info,str) else info
     if x.get('error') or (x.get('_debug') or {}).get('errors') or not info.get('task_name'):continue
     u=x.get('_usage') or x.get('token_usage') or {};perf=x.get('_perf') or {}
     vals.setdefault(info['task_name'],dict(score=float(x['reward']),source=str(p),cost=dict(input_tokens=u.get('input_tokens'),output_tokens=u.get('output_tokens'),num_tool_calls=perf.get('tool_calls'),num_model_calls=perf.get('model_calls'))))
 emit(model,'AutomationBench',method,vals,auto_tasks,[A/f for f in folders])
 return vals

# One declared primary policy per backbone and benchmark. Continuations supply missing cases only.
tb('qwen35','Base',['main_ablation_round404_20261027/local/campaign/jobs/terminalbench_fixed_base_s111','experiment_completion_round480_20261101/tb_jobs/qwen35_fixed_base'])
tb('qwen35','FCD',['progress_exploration_round355_20261025/jobs/38_typed_adaptive_stall_s111'])
tb('qwen35','Static anchor',['research_supplement_round326_20261021/official_scoring_round372/jobs/53_terminalbench_fixed_explore_s111'])
rerun557='qwen36_tb21_rerun_round557_20261109/jobs'
for arm,label,previous in [
 ('base','Base',['experiment_window_round455_20261031/jobs/qwen36_tb_fixed_base_s111','experiment_completion_round480_20261101/tb_jobs/qwen36_fixed_base','exploration_window_round509_20261103/jobs/qwen36_terminalbench_base_missing_s111']),
 ('fcd','FCD',['qwen36_tb21_main_round443_20261031/jobs/terminalbench_main_tb404_s111'])]:
 fresh=f'{rerun557}/{arm}'
 tb('qwen36',label,[fresh] if len(read(A/fresh/'terminal_scores.json').get('scores',{}))==len(tb_tasks) else previous)
for policy,label in [('fixed_base','Base'),('typed_adaptive_stall','FCD')]:
 tb('glm',label,[f'glm_baselines_round403_20261027/jobs/terminalbench_{policy}_s111'])
 skills('glm',label, [f'exploration_window_round509_20261103/jobs/glm_skillsbench_coupled_recovery_{phase}_s111' for phase in ('pilot','confirmation','remaining')] if label=='FCD' else [f'glm_baselines_round403_20261027/jobs/skillsbench_{policy}_s111'])
# Reuse the original fixed Base first, then missing-task supplements; never select by score.
skills('qwen35','Base',['skillsbench_official_round312_20261019','research_supplement_round326_20261021/jobs/03_skillsbench_fixed_base_s111','main_ablation_round404_20261027/local/campaign/jobs/skillsbench_fixed_base_s111'],source_arms={'skillsbench_official_round312_20261019':'base'})
skills('qwen35','FCD',[f'exploration_window_round509_20261103/jobs/qwen35_skillsbench_coupled_recovery_{phase}_s111' for phase in ('pilot','confirmation','remaining')])
# The selected coupled controller shares its nominal decoder with Base.
base_cell=CELLS['qwen35|SkillsBench|Base'];base_values={x['task']:{k:v for k,v in x.items() if k not in ('model','benchmark','method','task')} for x in TASKS if (x['model'],x['benchmark'],x['method'])==('qwen35','SkillsBench','Base') and not x.get('missing_as_failure')}
emit('qwen35','SkillsBench','Static anchor',base_values,skill_tasks,base_cell['sources'],matched_anchor=dict(temperature=.6,presence=0.),reuses_base=True)
repair554='qwen36_remote_skills_round559_20261110' if (A/'qwen36_remote_skills_round559_20261110/paper_promotion.json').exists() else 'qwen36_end_to_end_repair_round556_20261109' if (A/'qwen36_end_to_end_repair_round556_20261109/paper_promotion.json').exists() else 'qwen36_runtime_repair_round554_20261109'
for variant,label in [('base','Base'),('main','FCD')]:
 if label=='FCD' and 'qwen36|SkillsBench|FCD' in MAIN_SELECTION:
  selected=MAIN_SELECTION['qwen36|SkillsBench|FCD']
  UNDER_REVIEW.pop('qwen36|SkillsBench|FCD',None)
  skills('qwen36',label,[str(Path(f).relative_to(A)) for f in selected['sources']])
  CELLS['qwen36|SkillsBench|FCD'].update(seed=selected['seed'],configuration=selected['configuration'])
  continue
 if label=='FCD' and (A/repair554/'paper_promotion.json').exists():
  repaired_sources=[str(Path(f).relative_to(A)) for f in read(A/repair554/'paper_promotion.json')['sources']]
  repaired_tasks={x['task'] for f in repaired_sources for x in read(A/f/'manifest.json').get('rows',[]) if x.get('valid') and x.get('reward') is not None and x['task'] in skill_tasks}
  if len(repaired_tasks)>=len(skill_tasks)-MISSING_POLICY['maximum_missing_units'] and read(A/repair554/'protocol/verification.json').get('passed'):
   UNDER_REVIEW.pop('qwen36|SkillsBench|FCD',None)
   skills('qwen36',label,repaired_sources)
   continue
 skills('qwen36',label,[f'exploration_window_round509_20261103/jobs/qwen36_skillsbench_{variant}_full_s111'])
claw('qwen35','Base',['research_supplement_round326_20261021/jobs/01_clawarena_fixed_base_s111'],'fixed_base')
claw('qwen35','FCD',audio_policy='main_claw404',cases='clawarena_phase_exploration_round367_20261025/cases/confirm375_ablate_error_types_s111')
claw('qwen35','Static anchor',['research_supplement_round326_20261021/jobs/11_clawarena_fixed_explore_s111'],'fixed_explore')
for model,base in [('glm','glm_baselines_round403_20261027'),('qwen36','main_timeout_recovery_round451_20261031/qwen36_claw')]:
 for policy,label in [('fixed_base','Base'),('typed_adaptive_stall' if model=='glm' else 'main_claw404','FCD')]:
  claw(model,label,[f'{base}/jobs/clawarena_{policy}_s111'],policy)
main_auto=read(A/'automationbench_full_candidate_round470_20261101/selected_results.json');auto('qwen35','Base','automationbench_round439_20261031/base',True)
# Sources are fixed in the completed main-method selection manifest.
mainvals={};byfile=defaultdict(set)
for x in main_auto.get('tasks',[]):byfile[x['source']].add(x['name'])
for source,names in byfile.items():
 for line in Path(source).open():
  if not line.endswith('\n'):continue
  x=json.loads(line);info=x.get('info') or {};info=json.loads(info) if isinstance(info,str) else info;name=info.get('task_name')
  if name not in names or name in mainvals or x.get('error') or (x.get('_debug') or {}).get('errors'):continue
  u=x.get('_usage') or x.get('token_usage') or {};p=x.get('_perf') or {};mainvals[name]=dict(score=float(x['reward']),source=source,cost=dict(input_tokens=u.get('input_tokens'),output_tokens=u.get('output_tokens'),num_tool_calls=p.get('tool_calls'),num_model_calls=p.get('model_calls')))
emit('qwen35','AutomationBench','FCD',mainvals,auto_tasks,[A/'automationbench_full_candidate_round470_20261101/selected_results.json'])
assert all(abs(mainvals[x['name']]['score']-x['score'])<1e-9 for x in main_auto['tasks'])
for model in ['qwen35','glm','qwen36']:
 for policy,label in [('fixed_base_s111_native','Base'),('auto_typed_balanced_p2468_s111','FCD')]:
  if model=='qwen35':continue
  if model=='qwen36' and label=='FCD' and 'qwen36|AutomationBench|FCD' in MAIN_SELECTION:
   selected=MAIN_SELECTION['qwen36|AutomationBench|FCD']
   auto(model,label,[str(Path(f).relative_to(A)) for f in selected['sources']])
   CELLS['qwen36|AutomationBench|FCD'].update(seed=selected['seed'],configuration=selected['configuration'])
   continue
  auto(model,label,f'exploration_window_round509_20261103/jobs/qwen36_automationbench_{"base" if label=="Base" else "main"}_full_s111' if model=='qwen36' else ([f'exploration_window_round509_20261103/jobs/glm_automationbench_reason09_action04_{phase}_s111' for phase in ('pilot','confirmation','remaining')] if label=='FCD' else f'experiment_completion_round480_20261101/jobs/{model}_automationbench_{policy}'))
for policy,label in [('sentry_author','Sentry'),('sentinel_author','Sentinel'),('gwa_author','GWA')]:
 if label=='Sentry':
  skills('qwen35',label,[f'paper_skills_round458_20261101/baseline/jobs/skillsbench_sentry_author_stream{i}' for i in [0,1]])
  tb('qwen35',label,[f'sentry_tb_repair_round476_20261101/stream{i}' for i in [0,1]])
  nonfolders=[f'paper_skills_round458_20261101/baseline/jobs/clawarena_sentry_author_stream{i}' for i in [0,1]]
 elif label=='Sentinel':
  skills('qwen35',label,['paper_skills_round458_20261101/baseline/jobs/skillsbench_sentinel_author'])
  tb('qwen35',label,['paper_skills_round458_20261101/baseline/jobs/terminalbench_sentinel_author','experiment_completion_round480_20261101/tb_jobs/qwen35_sentinel_author'])
  nonfolders=['sentinel_audit_round459_20261101/sentinel_full']
 else:
  skills('qwen35',label,['paper_skills_round458_20261101/baseline/jobs/skillsbench_gwa_author'])
  tb('qwen35',label,['paper_skills_round458_20261101/baseline/jobs/terminalbench_gwa_author','experiment_completion_round480_20261101/tb_jobs/qwen35_gwa_author'])
  nonfolders=['paper_skills_round458_20261101/baseline/jobs/clawarena_gwa_author']
 claw('qwen35',label,nonfolders,policy)
 auto('qwen35',label,f'experiment_completion_round480_20261101/jobs/qwen35_automationbench_{policy}_s111')
# Switch the matched component family together after the five removals finish.
MATCHED552=A/'qwen35_paper_completion_round552_20261108/skills_ablations'
matched552=all(sum(bool(x.get('valid')) and x.get('reward') is not None for x in read(MATCHED552/m/'manifest.json').get('rows',[]))>=len(skill_tasks)-MISSING_POLICY['maximum_missing_units'] for m in ['no_loop','no_error_trigger','no_adaptive','temperature_only','presence_only'])
if matched552:(OUT/'data/ablation_reference.json').write_text(json.dumps({'qwen35|SkillsBench|FCD':CELLS['qwen35|SkillsBench|FCD']},indent=2))
for mode,label in [('no_loop','w/o loop trigger'),('no_error_trigger','w/o error trigger'),('no_adaptive','w/o adaptive strength'),('temperature_only','temperature only'),('presence_only','presence only')]:
 tb('qwen35',label,[f'main_ablation_round404_20261027/local/campaign/jobs/terminalbench_ablate_tb_{mode}404_s111',f'experiment_completion_round480_20261101/tb_jobs/qwen35_ablate_tb_{mode}404'])
 node='local' if mode=='no_adaptive' else 'node189'
 claw('qwen35',label,[f'main_ablation_round404_20261027/{node}/campaign/jobs/clawarena_ablate_claw_{mode}404_s111'],f'ablate_claw_{mode}404')
 skills('qwen35',label,[f'qwen35_paper_completion_round552_20261108/skills_ablations/{mode}'] if matched552 else [f'main_ablation_round404_20261027/node189/campaign/jobs/skillsbench_ablate_skills_{mode}404_s111'])
 amode='no_error' if mode=='no_error_trigger' else mode
 auto('qwen35',label,f'experiment_completion_round480_20261101/jobs/qwen35_automationbench_auto_typed_balanced_p2468_{amode}_s111')
# Registered routing ablations enter the paper only when full-roster scoring is available.
for mode,label in [('shared_phase_parameters','shared phase parameters'),('untyped_error_recovery','untyped error recovery')]:
 if matched552:skills('qwen35',label,[f'qwen35_paper_completion_round552_20261108/skills_ablations/{mode}'])
 elif SUPPLEMENTS:
  skills('qwen35',label,[])
 if SUPPLEMENTS:
  tb('qwen35',label,[])
  if supplemental('qwen35','ClawArena-Team',label):claw('qwen35',label)
 auto('qwen35',label,f'automation_ablations_round499_20261102/jobs/{mode}')
 auto('glm',label,f'parallel_ablations_round500_20261102/glm/{mode}')
# Exact reference-policy equivalences reuse complete trajectories.
for target,source in SUPPLEMENTS.get('equivalent_cells',{}).items():
 if source not in CELLS:continue
 model,bench,method=target.split('|');original=CELLS[source]
 vals={x['task']:{k:v for k,v in x.items() if k not in ('model','benchmark','method','task')}
       for x in TASKS if '|'.join([x['model'],x['benchmark'],x['method']])==source and not x.get('missing_as_failure')}
 expected=auto_tasks if bench=='AutomationBench' else audio if bench=='ClawAudio' else non if bench=='ClawNonAudio' else claw_tasks
 emit(model,bench,method,vals,expected,original['sources'],equivalent_to=source)
# Compact logical accounting from the same complete selected trajectories.
for c in CELLS.values():
 if c['benchmark']!='AutomationBench':continue
 rows=[x for x in TASKS if (x['model'],x['benchmark'],x['method'])==(c['model'],c['benchmark'],c['method'])]
 c['cost']={}
 for key in ['input_tokens','output_tokens','num_tool_calls','num_model_calls']:
  vals=[x.get('cost',{}).get(key) for x in rows]
  if all(v is not None for v in vals):c['cost'][key]=sum(vals)/len(vals)
# Sentry's actor exporter omits internal recovery generations and auxiliary calls.
# Keep those counters as source data until full author-runtime accounting is available.
for c in CELLS.values():
 if c['benchmark']=='AutomationBench' and c['method']=='Sentry':
  c['official_export_cost']=dict(c['cost']);c['cost']={};c['cost_basis']='Complete Sentry actor and auxiliary runtime accounting pending.'
# Domain-level AutomationBench results and paired task-level uncertainty.
domains=[]
for domain in ['sales','marketing','operations','support','finance','hr']:
 row=dict(domain=domain)
 for method,values in [('Base',{x['task']:x for x in TASKS if x['model']=='qwen35' and x['benchmark']=='AutomationBench' and x['method']=='Base'}),('FCD',mainvals)]:
  vs=[v['score'] for k,v in values.items() if k.startswith(domain+'.')];row[method]=dict(n=len(vs),mean=sum(vs)/len(vs),passed=sum(v==1 for v in vs))
 domains.append(row)
paired=[]
for model in ['qwen35','qwen36','glm']:
 for bench in ['ClawArena-Team','ClawAudio','AutomationBench']:
  base={x['task']:x for x in TASKS if (x['model'],x['benchmark'],x['method'])==(model,bench,'Base')};ours={x['task']:x for x in TASKS if (x['model'],x['benchmark'],x['method'])==(model,bench,'FCD')}
  if not base or set(base)!=set(ours):continue
  wins=sum(ours[k]['score']>base[k]['score'] for k in base);losses=sum(ours[k]['score']<base[k]['score'] for k in base)
  paired.append(dict(model=model,benchmark=bench,n=len(base),wins=wins,losses=losses,ties=len(base)-wins-losses))
snapshot=dict(at=datetime.now(timezone.utc).isoformat(),cells=CELLS,pending=PENDING,domains=domains,paired=paired,protocol=dict(task_rosters={'TB2.1':tb_tasks,'SkillsBench':skill_tasks,'ClawArena-Team':claw_tasks,'AutomationBench':auto_tasks},primary_seed=111,seed_exceptions={'qwen35|SkillsBench|Base':'Original fixed Base trajectories retain their original unregistered native seeds; missing-task supplements use seed111.'},selection='One frozen main policy per benchmark/backbone; first valid case outcome, including zero; Formal groups missing at most five tasks/scenarios assign those missing units zero reward on the full roster; other incomplete cells remain blank.'))
(OUT/'data/results_snapshot.json').write_text(json.dumps(snapshot,indent=2))
with (OUT/'data/complete_results.csv').open('w',newline='') as f:
 keys=['model','benchmark','method','n','observed_n','missing_as_failure_n','passed','rate','mean'];w=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore');w.writeheader();w.writerows(CELLS.values())
with (OUT/'data/task_results.jsonl').open('w') as f:
 for r in TASKS:f.write(json.dumps(r)+'\n')
print('COMPLETE_CELLS',len(CELLS),'PENDING_CELLS',len(PENDING))
for key,c in CELLS.items():print(key,c['passed'],c.get('rounds',c['n']),round(c['mean']*100,3),c.get('cost',{}))
print('DOMAINS',json.dumps(domains));print('PAIRED',json.dumps(paired))

# Preserve central source references when regenerating paper data.
import runpy
runpy.run_path(str(OUT/'scripts/centralize_paths.py'),run_name='__main__')
