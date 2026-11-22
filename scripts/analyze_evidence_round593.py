"""Task-paired, seed-paired summaries from complete frozen configurations."""
import json
from pathlib import Path
import statistics
import time
import numpy as np
R=Path('/cpfs01/pnx/power_agent');D=R/'artifacts/qwen35_evidence_priority_round593_20261114'
def read(p):
 try:return json.loads(p.read_text())
 except (OSError,json.JSONDecodeError):return {}
def write(p,v):
 p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp593');t.write_text(json.dumps(v,indent=2));t.replace(p)
def score_rows(j):
 f=Path(j['folder'])
 if j['benchmark']=='automationbench':
  from scripts.assess_automation_tuning_round493 import outcomes
  return {k:(v['score'],1.) for k,v in outcomes(f).items()}
 if j['benchmark']=='skillsbench':return {r['task']:(float(r['reward']),1.) for r in read(f/'manifest.json').get('rows',[]) if r.get('valid') and r.get('reward') is not None}
 if j['benchmark']=='terminalbench':return {k:(float(v),1.) for k,v in read(f/'terminal_scores.json').get('scores',{}).items()}
 result={}
 for folder,allowed in trajectory_sources(j):
  for r in read(folder/'report.json').get('scenarios',[]):
   if allowed is None or r['scenario_id'] in allowed:
    result[r['scenario_id']]=(float(r['rounds_passed']),float(r['rounds_total']))
 return result

def trajectory_sources(j):
 correction=read(D/'protocol_corrections595.json')
 target=correction.get('jobs',{}).get(j['id'])
 if j['benchmark']!='clawarena_audio' or not target:return [(Path(j['folder']),None)]
 non=set(correction['non_audio_tasks'])
 spec=read(Path(j['spec']))
 return [(Path(j['folder']),set(spec['tasks'])-non),(Path(target),non)]

def records(j,filename):
 for folder,allowed in trajectory_sources(j):
  p=folder/filename
  if not p.exists():continue
  for line in p.open():
   if not line.endswith('\n'):continue
   v=json.loads(line)
   if allowed is None or v.get('scenario') in allowed:yield v

def summarize_completed(j,rows):
 f=Path(j['folder']);suffix='_paper_pool595' if len(trajectory_sources(j))>1 else ''
 cache=D/'analysis/jobs'/f"{j['id']}{suffix}.json"
 if cache.exists():return read(cache)
 costs=dict(requests=0,prompt_tokens=0,completion_tokens=0,cached_prompt_tokens=0,request_seconds=0.)
 for v in records(j,'physical_calls.jsonl'):
  if v.get('status')!=200:continue
  usage=v.get('usage') or {};costs['requests']+=1
  for k in ('prompt_tokens','completion_tokens'):costs[k]+=usage.get(k,0) or 0
  costs['cached_prompt_tokens']+=(usage.get('prompt_tokens_details') or {}).get('cached_tokens',0) or 0
  costs['request_seconds']+=v.get('seconds',0.) or 0.
 segments={}
 for v in records(j,'research_replies.jsonl'):
  plan=v.get('progress_plan') or {}
  if v.get('role')!='main' or not plan.get('observed_new_public_cycle'):continue
  state=plan['state'];key=v.get('scenario');streams=segments.setdefault(key,[[]])
  if streams[-1] and state.get('public_turn',0)<=streams[-1][-1].get('public_turn',0):streams.append([])
  streams[-1].append(state)
 states=[s for streams in segments.values() for stream in streams for s in stream]
 errors=recovered2=recovered3=eligible2=eligible3=0
 for streams in segments.values():
  for stream in streams:
   for i,s in enumerate(stream):
    if not s.get('public_error'):continue
    errors+=1
    for horizon in (2,3):
     future=stream[i+1:i+1+horizon]
     if len(future)!=horizon:continue
     clean=any(not x.get('public_error') and not x.get('repeated_action_output') for x in future)
     if horizon==2:eligible2+=1;recovered2+=clean
     else:eligible3+=1;recovered3+=clean
 mechanisms=dict(public_cycles=len(states),active_fraction=statistics.mean(bool(s.get('active')) for s in states) if states else None,
  loop_fraction=statistics.mean(bool(s.get('repeated_action_output')) for s in states) if states else None,
  active_pressure_mean=statistics.mean(s.get('pressure',0.) for s in states if s.get('active')) if any(s.get('active') for s in states) else None,
  public_error_cycles=errors,error_free_within2=recovered2/eligible2 if eligible2 else None,error_free_within3=recovered3/eligible3 if eligible3 else None,
  eligible_error_cycles2=eligible2,eligible_error_cycles3=eligible3,
  interpretation='Public tool-error recovery proxy, not verifier correctness. Segments split on non-increasing public turn.')
 value=dict(id=j['id'],benchmark=j['benchmark'],seed=j['seed'],arm=j['arm'],n=len(rows),score=sum(x[0] for x in rows.values())/sum(x[1] for x in rows.values()),costs=costs,mechanisms=mechanisms,folder=str(f),trajectory_sources=[dict(folder=str(p),tasks=sorted(allowed) if allowed is not None else None) for p,allowed in trajectory_sources(j)])
 write(cache,value);return value

def paired(candidate,control):
 shared=sorted(set(candidate)&set(control));seeds=[];a=[];b=[];weights=[]
 for seed in shared:
  x,y=candidate[seed],control[seed];names=sorted(set(x)&set(y))
  if not names:continue
  seeds.append(seed);a.append([x[n][0] for n in names]);b.append([y[n][0] for n in names]);weights.append([x[n][1] for n in names])
 if not seeds:return None
 if len({len(x) for x in a})!=1:return dict(paired_seeds=seeds,status='await_same_roster')
 a,b,w=map(np.asarray,(a,b,weights));rng=np.random.default_rng(593)
 draws=2000;seed_indices=rng.integers(0,len(seeds),(draws,len(seeds)))
 task_indices=rng.integers(0,a.shape[1],(draws,a.shape[1]))
 delta=[]
 for i in range(draws):
  si=seed_indices[i];ti=task_indices[i]
  diff=(a[si][:,ti]-b[si][:,ti]).sum(axis=1)/w[si][:,ti].sum(axis=1)
  delta.append(float(diff.mean()))
 per_seed=((a-b).sum(axis=1)/w.sum(axis=1)).tolist()
 return dict(paired_seeds=seeds,tasks_or_scenario_clusters=a.shape[1],delta_mean=statistics.mean(per_seed),delta_by_seed=dict(zip(map(str,seeds),per_seed)),
  paired_cluster_bootstrap95=np.quantile(delta,[.025,.975]).tolist(),resampling='paired seeds and task/scenario clusters; round counts remain inside scenario clusters')

def analyze():
 reg=read(D/'registration.json');queue=read(D/'status.json');completed={r['id'] for r in queue.get('jobs',[]) if r['phase']=='complete'}
 results=[];groups={}
 for j in reg['jobs']:
  if j['id'] not in completed:continue
  rows=score_rows(j)
  if len(rows)!=j['planned']:continue
  value=summarize_completed(j,rows);results.append(value)
  spec=read(Path(j['spec']));budget=spec['total_output_budget'] if spec.get('matched_output_budget593') else 'standard'
  # Transfer is a separate, prespecified group.
  group=j['benchmark']+':'+str(budget)
  groups.setdefault(group,{}).setdefault(j['arm'],{})[j['seed']]=rows
 comparisons=[];stability=[]
 for group,arms in groups.items():
  for arm,seeds in arms.items():
   means=[sum(x[0] for x in rows.values())/sum(x[1] for x in rows.values()) for rows in seeds.values()]
   stability.append(dict(group=group,arm=arm,seeds=sorted(seeds),mean=statistics.mean(means),seed_std=statistics.stdev(means) if len(means)>1 else None))
  for control in arms:
   if control=='fcd' or 'fcd' not in arms:continue
   result=paired(arms['fcd'],arms[control])
   if result:comparisons.append(dict(group=group,candidate='fcd',control=control,**result))
 write(D/'analysis/summary.json',dict(at=time.time(),completed_configurations=len(results),results=results,stability=stability,comparisons=comparisons))
if __name__=='__main__':
 while True:
  try:analyze()
  except Exception as error:write(D/'analysis/last_error.json',dict(at=time.time(),error_type=type(error).__name__,message=str(error)))
  states=read(D/'status.json').get('jobs',[])
  correction=read(D/'protocol_corrections595.json')
  correction_states=read(Path(correction['status'])).get('jobs',[]) if correction else []
  corrections_done=not correction or correction_states and all(x['phase'] in ('complete','needs_attention') for x in correction_states)
  if states and all(x['phase'] in ('complete','needs_attention') for x in states) and corrections_done:break
  time.sleep(60)
