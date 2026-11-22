"""Account for every model reply, including truncated thought and phase continuations."""
import collections,json
from datetime import datetime
from pathlib import Path
P=Path(__file__).resolve().parents[1];snapshot=json.loads((P/'data/results_snapshot.json').read_text());rows=[json.loads(s) for s in (P/'data/task_results.jsonl').open()];out={}
for method in ['FCD','Sentinel']:
 selected=[r for r in rows if (r['model'],r['benchmark'],r['method'])==('qwen35','AutomationBench',method)]
 if len(selected)!=600:continue
 byfile=collections.defaultdict(set)
 for r in selected:byfile[r['source']].add(r['task'])
 tasks={}
 for source,names in byfile.items():
  for line in Path(source).open():
   if not line.endswith('\n'):continue
   x=json.loads(line);i=x.get('info') or {};i=json.loads(i) if isinstance(i,str) else i;name=i.get('task_name')
   if name not in names or name in tasks or x.get('error') or (x.get('_debug') or {}).get('errors'):continue
   timing=x['timing']['generation'];tasks[name]=dict(folder=Path(source).parent,start=timing['start'],end=timing['end'],calls=(x.get('_perf') or {}).get('model_calls'),events=[])
 for folder in {Path(p).parent for p in byfile}:
  path=folder/'sampling_stages.jsonl'
  if not path.exists():continue
  for line in path.open():
   x=json.loads(line);name=x.get('scenario')
   if name not in tasks or tasks[name]['folder']!=folder:continue
   t=tasks[name];at=datetime.fromisoformat(x['at']).timestamp()
   if t['start']<=at<=t['end']:t['events'].append(x)
 assert len(tasks)==600
 non_model=collections.Counter()
 if method=='Sentinel':
  for folder in {Path(p).parent for p in byfile}:
   log=folder/'paper_baseline_round401.jsonl'
   if not log.exists():continue
   for line in log.open():
    e=json.loads(line);name=e.get('scenario')
    if name not in tasks or e.get('component') not in ['author_recovery_budget_exhausted','live_evidence_regather']:continue
    t=tasks[name];at=datetime.fromisoformat(e['at']).timestamp()
    if t['folder']==folder and t['start']<=at<=t['end']:non_model[name]+=1
 mismatches=[name for name,t in tasks.items() if len(t['events'])+non_model[name]!=t['calls']]
 if mismatches:print(method,'Incomplete trace coverage',len(mismatches));continue
 events=[x for t in tasks.values() for x in t['events']]
 physical={k:sum(e['physical_usage'].get(field,0) for e in events)/600 for k,field in [('input_tokens','prompt_tokens'),('output_tokens','completion_tokens')]}
 logical={k:sum(e['logical_usage'].get(field,0) for e in events)/600 for k,field in [('input_tokens','prompt_tokens'),('output_tokens','completion_tokens')]}
 key='qwen35|AutomationBench|'+method;c=snapshot['cells'][key];export=c.get('official_export_cost',c['cost']);c['official_export_cost']=export;c['cost']=dict(export,**physical,num_physical_calls=sum(len(e['stages']) for e in events)/600,num_logical_replies=len(events)/600);c['cost_basis']='Selected first-valid task generation intervals; complete runtime trace coverage; all generated tokens and phase-continuation inputs counted.'
 out[method]=dict(n=600,logical_replies=len(events),non_model_controller_replies=sum(non_model.values()),physical_calls=sum(len(e['stages']) for e in events),physical_per_task=physical,logical_per_task=logical,official_export_per_task=export)
(P/'data/trace_costs.json').write_text(json.dumps(out,indent=2));(P/'data/results_snapshot.json').write_text(json.dumps(snapshot,indent=2));print(json.dumps(out,indent=2))
