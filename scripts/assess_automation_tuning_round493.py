"""Read-only, same-task assessment; never changes or stops experiment processes."""
import argparse,json,time,statistics,os
from pathlib import Path
R=Path('/cpfs01/pnx/power_agent');A=R/'artifacts';D=A/'automation_assessment_round493_20261102'
def read(p):return json.loads(p.read_text()) if p.exists() else {}
def outcomes(folder):
 vals={}
 for p in sorted(folder.glob('attempt*.completed.jsonl')):
  for l in p.open():
   if not l.endswith('\n'):continue
   x=json.loads(l);i=x.get('info')or{};i=json.loads(i) if isinstance(i,str) else i
   n=i.get('task_name')
   if n and not x.get('error') and not (x.get('_debug')or{}).get('errors'):
    vals.setdefault(n,dict(score=float(x['reward']),truncated=bool(x.get('is_truncated')),step_limit=x.get('stop_condition')=='max_turns_reached'))
 return vals

def compare(v,c,tasks):
 names=set(v)&set(c)&set(tasks)
 if not names:return dict(n=0,complete=False)
 return dict(n=len(names),complete=len(names)==len(tasks),candidate_truncations=sum(v[t].get('truncated',False) for t in names),control_truncations=sum(c[t]['truncated'] for t in names) if all('truncated' in c[t] for t in names) else None,candidate_step_limits=sum(v[t].get('step_limit',False) for t in names),control_step_limits=sum(c[t]['step_limit'] for t in names) if all('step_limit' in c[t] for t in names) else None,candidate_mean=statistics.mean(v[t]['score'] for t in names),control_mean=statistics.mean(c[t]['score'] for t in names),delta=statistics.mean(v[t]['score']-c[t]['score'] for t in names))

def assess():
 controls={m:{} for m in ('qwen35','glm')}
 for l in (R/'paper/feedback_conditioned_sampling/data/task_results.jsonl').open():
  x=json.loads(l)
  if x['benchmark']=='AutomationBench' and x['model'] in controls:controls[x['model']].setdefault(x['method'],{})[x['task']]=dict(score=x['score'])
 F=A/'experiment_completion_round480_20261101/jobs'
 for p,label in [('fixed_base_s111_native','Base'),('auto_typed_balanced_p2468_s111','FCD')]:controls['glm'][label]=outcomes(F/f'glm_automationbench_{p}')
 controls['qwen35']['Sentry']=outcomes(F/'qwen35_automationbench_sentry_author_s111')
 primary=read(A/'automation_gap_audit_round491_20261102/task_metrics.json').get('main',{})
 for n,v in controls['qwen35'].get('FCD',{}).items():
  if n in primary:v.update(truncated=primary[n]['truncated'],step_limit=primary[n]['stop']=='max_turns_reached')
 rows=[];decisions=[]
 for run in ('automation_main_local_round490_20261102','automation_anchor_round492_20261102'):
  d=A/run;reg=read(d/'registration.json');jobs=reg['jobs'];values={j['id']:outcomes(Path(j['folder'])) for j in jobs}
  for j in jobs:
   v=values[j['id']]
   if not v and j['phase']!='pilot':continue
   rows.append(dict(run=run,id=j['id'],phase=j['phase'],diagnostic=j.get('diagnostic',False),completed=len(v),planned=j['planned'],mean=statistics.mean(z['score'] for z in v.values()) if v else None,thought_truncations=sum(z['truncated'] for z in v.values()),step_limits=sum(z['step_limit'] for z in v.values()),comparisons={label:compare(v,c,reg['phases'][j['model']][j['phase']]) for label,c in controls[j['model']].items()},status=read(Path(j['folder'])/'status.json')))
  for m in ('qwen35','glm'):
   pilots=[j for j in jobs if j['model']==m and j['phase']=='pilot' and not j.get('diagnostic')]
   if not all(len(values[j['id']])==j['planned'] for j in pilots):decisions.append(dict(run=run,model=m,stage='await_complete_fixed_pilot'));continue
   winner=max(pilots,key=lambda j:statistics.mean(z['score'] for z in values[j['id']].values()))
   conf=next(j for j in jobs if j['model']==m and j['variant']==winner['variant'] and j['phase']=='confirmation');combined={**values[winner['id']],**values[conf['id']]};tasks=reg['phases'][m]['pilot']+reg['phases'][m]['confirmation'];checks={k:compare(combined,c,tasks) for k,c in controls[m].items()}
   if len(values[conf['id']])!=conf['planned']:stage='await_independent_confirmation'
   elif not all(c['complete'] for c in checks.values()):stage='await_matched_controls'
   elif all(c['delta']>0 for c in checks.values()):stage='confirmed_above_available_same_model_controls'
   else:stage='not_confirmed_do_not_claim_improvement'
   decisions.append(dict(run=run,model=m,winner=winner['variant'],stage=stage,comparisons=checks,sentry_comparison_available=m=='qwen35'))
 formal=[]
 for f in sorted(F.iterdir()):
  if 'automationbench' not in f.name or not f.name.startswith(('qwen35_','glm_')):continue
  if f.name=='glm_automationbench_fixed_base_s111':continue
  s=read(f/'status.json')
  if s:formal.append(dict(job=f.name,**s))
 return dict(at=time.time(),scope='Read-only assessment. No process signals, service changes, model requests, or benchmark score edits.',rows=rows,decisions=decisions,other_experiments=formal)

def main():
 p=argparse.ArgumentParser();p.add_argument('--watch',action='store_true');p.add_argument('--hours',type=float,default=24);args=p.parse_args();D.mkdir(exist_ok=True);end=time.monotonic()+args.hours*3600;last=None
 while True:
  result=assess();tmp=D/f'status.{os.getpid()}.tmp';tmp.write_text(json.dumps(result,indent=2));tmp.replace(D/'status.json')
  signature=[(x['id'],x['completed']) for x in result['rows']]+[(x['job'],x.get('completed'),x.get('phase')) for x in result['other_experiments']]
  if signature!=last:
   with (D/'progress.jsonl').open('a') as f:f.write(json.dumps(dict(at=result['at'],counts=signature,decisions=result['decisions']))+'\n')
   last=signature
  if not args.watch or time.monotonic()>=end:break
  time.sleep(60)
 print(json.dumps(dict(rows=len(result['rows']),decisions=result['decisions'],artifact=str(D/'status.json'))))
if __name__=='__main__':main()
