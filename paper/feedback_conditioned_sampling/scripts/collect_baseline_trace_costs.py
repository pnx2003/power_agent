"""Reconstruct complete baseline costs from selected task intervals and physical RPCs."""
import collections,json
from datetime import datetime,timezone,timedelta
from pathlib import Path
P=Path(__file__).resolve().parents[1];R=P.parents[1];A=R/'artifacts'
snapshot=json.loads((P/'data/results_snapshot.json').read_text());output={}
for method in ['Base','Sentry','GWA']:
 folder=A/'automationbench_round439_20261031/base' if method=='Base' else A/f'experiment_completion_round480_20261101/jobs/qwen35_automationbench_{method.lower()}_author_s111'
 selected={};expected={}
 if method=='Base':
  expected={r['name']:r for r in json.loads((folder/'selected_results.json').read_text())['tasks']}
  files=[folder/'full.completed.jsonl',folder/'full-g1.completed.jsonl']
 else:files=sorted(folder.glob('attempt*.completed.jsonl'))
 for f in files:
  if not f.exists():continue
  for line in f.open():
   if not line.endswith('\n'):continue
   x=json.loads(line);info=x.get('info') or {};info=json.loads(info) if isinstance(info,str) else info;name=info.get('task_name')
   if not name or name in selected:continue
   if method!='Base' and (x.get('error') or (x.get('_debug') or {}).get('errors')):continue
   if expected and (name not in expected or abs(x['reward']-expected[name]['score'])>1e-9):continue
   g=x['timing']['generation'];perf=x.get('_perf') or {}
   selected[name]=dict(source=str(f),start=g['start'],end=g['end'],score=x['reward'],actor_calls=perf.get('model_calls'),tool_calls=perf.get('tool_calls'),records=[])
 if method=='Base':
  smoke=json.loads((folder/'smoke.json').read_text());end=datetime.fromisoformat(smoke['meta']['timestamp']).replace(tzinfo=timezone(timedelta(hours=8))).timestamp();start=end-smoke['meta']['duration_seconds']
  for x in smoke['tasks']:
   name=x['name']
   if name in selected:continue
   assert abs(expected[name]['score']-x['score'])<1e-9
   selected[name]=dict(source=str(folder/'smoke.json'),start=start,end=end,score=x['score'],actor_calls=x['num_model_calls'],tool_calls=x['num_tool_calls'],records=[])
 for line in (folder/'physical_calls.jsonl').open():
  if not line.endswith('\n'):continue
  x=json.loads(line);name=x.get('scenario');t=selected.get(name)
  if not t:continue
  at=datetime.fromisoformat(x['at']).timestamp()
  if t['start']<=at<=t['end']:t['records'].append(x)
 missing=[];mismatches=[]
 for name,t in selected.items():
  ids={x.get('reply_id') for x in t['records'] if x.get('status')==200 and x.get('usage')}
  if not t['records'] and t['actor_calls']:missing.append(name)
  if len(ids)<t['actor_calls']:mismatches.append(dict(task=name,actor_calls=t['actor_calls'],physical_reply_ids=len(ids)))
 details={name:dict(source=t['source'],score=t['score'],actor_calls=t['actor_calls'],physical_calls=len(t['records']),input_tokens=sum((x.get('usage') or {}).get('prompt_tokens',0) or 0 for x in t['records']),output_tokens=sum((x.get('usage') or {}).get('completion_tokens',0) or 0 for x in t['records']),tool_calls=t['tool_calls'],phases=dict(collections.Counter(x.get('phase','unknown') for x in t['records']))) for name,t in selected.items()}
 report=dict(n=len(selected),missing_trace_tasks=missing,logical_call_mismatches=mismatches,tasks=details)
 if len(selected)==600 and not missing and not mismatches:
  totals={k:sum(t[k] or 0 for t in details.values()) for k in ['physical_calls','input_tokens','output_tokens','tool_calls']}
  key='qwen35|AutomationBench|'+method;c=snapshot['cells'][key];assert abs(c['mean']-sum(t['score'] for t in selected.values())/600)<1e-9
  c.setdefault('official_export_cost',dict(c['cost']));c['cost']=dict(c['cost'],input_tokens=totals['input_tokens']/600,output_tokens=totals['output_tokens']/600,num_physical_calls=totals['physical_calls']/600,num_tool_calls=totals['tool_calls']/600,num_logical_replies=sum(t['actor_calls'] for t in selected.values())/600);c['cost_basis']='All physical RPCs, including auxiliary generations and failures, matched to selected task generation intervals;600 task coverage and logical call coverage verified; physical retries included.';report.update(verified=True,totals=totals)
 else:report['verified']=False
 output[method]=report
 print(method,'tasks',len(selected),'missing',len(missing),'mismatched',len(mismatches),'verified',report['verified'])
(P/'data/baseline_trace_costs.json').write_text(json.dumps(output,indent=2));(P/'data/results_snapshot.json').write_text(json.dumps(snapshot,indent=2))
