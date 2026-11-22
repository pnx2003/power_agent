"""Summarize execution diagnostics from the selected 600-task main evaluation."""
import collections,json
from datetime import datetime
from pathlib import Path
PAPER=Path(__file__).resolve().parents[1];rows=[json.loads(s) for s in (PAPER/'data/task_results.jsonl').open()];selected=[r for r in rows if (r['model'],r['benchmark'],r['method'])==('qwen35','AutomationBench','FCD')]
byfile=collections.defaultdict(set)
for r in selected:byfile[r['source']].add(r['task'])
tasks={};empty_count=0;empty_tasks=set();error_count=0
for source,names in byfile.items():
 for line in Path(source).open():
  if not line.endswith('\n'):continue
  x=json.loads(line);info=x.get('info') or {};info=json.loads(info) if isinstance(info,str) else info;name=info.get('task_name')
  if name not in names or name in tasks or x.get('error') or (x.get('_debug') or {}).get('errors'):continue
  timing=x['timing']['generation'];last=(x.get('completion') or [{}])[-1]
  tasks[name]=dict(source=source,start=timing['start'],end=timing['end'],truncated=bool(x.get('is_truncated')),last_stop=(x.get('_debug',{}).get('stop_reasons') or [None])[-1],stop=x.get('stop_condition'),thought_only=bool(last.get('reasoning_content')) and not last.get('tool_calls') and not last.get('content'),score=float(x['reward']))
  for m in x.get('completion',[]):
   if m.get('role')!='tool':continue
   try:v=json.loads(m.get('content',''))
   except (ValueError,TypeError):continue
   if isinstance(v,dict) and v.get('results')==[]:empty_count+=1;empty_tasks.add(name)
assert len(tasks)==600
runtime=[]
for folder in {Path(p).parent for p in byfile}:
 path=folder/'sampling_stages.jsonl'
 if not path.exists():continue
 for line in path.open():
  x=json.loads(line);name=x.get('scenario')
  if name not in tasks or folder!=Path(tasks[name]['source']).parent:continue
  at=datetime.fromisoformat(x['at']).timestamp();task=tasks[name]
  if not task['start']<=at<=task['end']:continue
  runtime.append(x)
unfinished=[x for x in runtime if not x.get('natural_thought_close')]
unique={x['scenario'] for x in unfinished};truncated={k for k,v in tasks.items() if v['truncated']}
assert unique==truncated
assert len(unfinished)==len(unique)
assert all(x['generated_tokens']==65536 for x in unfinished)
assert all(tasks[t]['last_stop']=='length' and tasks[t]['thought_only'] for t in unique)
active=sum(bool(x.get('progress_plan',{}).get('state',{}).get('active')) for x in unfinished)
report=dict(n=600,selected_runtime_replies=len(runtime),unfinished_thought_tasks=len(unique),unfinished_thought_fraction=len(unique)/600,unfinished_inactive=len(unfinished)-active,unfinished_active=active,unfinished_tokens_per_reply=65536,step_limit_tasks=sum(v['stop']=='max_turns_reached' for v in tasks.values()),empty_search_observations=empty_count,tasks_with_empty_search=len(empty_tasks),failed_thought_mean_reward=sum(tasks[t]['score'] for t in unique)/len(unique),join='Selected first-valid outcome per task; runtime events matched to its source directory and generation time interval.')
report['logical_usage_per_task']={k:sum(x['logical_usage'].get(field,0) for x in runtime)/600 for k,field in [('input_tokens','prompt_tokens'),('output_tokens','completion_tokens')]}
report['physical_usage_per_task']={k:sum(x.get('physical_usage',{}).get(field,0) for x in runtime)/600 for k,field in [('input_tokens','prompt_tokens'),('output_tokens','completion_tokens')]}
(PAPER/'data/runtime_diagnostics.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
