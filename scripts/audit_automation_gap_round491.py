"""Read-only paired audit of selected native FCD and author Sentry outcomes."""
import collections,json,statistics,time
from datetime import datetime
from pathlib import Path
R=Path('/cpfs01/pnx/power_agent');A=R/'artifacts';D=A/'automation_gap_audit_round491_20261102';D.mkdir(exist_ok=True)
def stream(p):
 if not p.exists():return
 for l in p.open():
  if l.endswith('\n'):yield json.loads(l)
def info(x):
 i=x.get('info')or{};return json.loads(i) if isinstance(i,str) else i
def valid(x):return not x.get('error') and not (x.get('_debug')or{}).get('errors') and info(x).get('task_name')
manifest=json.loads((A/'automationbench_full_candidate_round470_20261101/selected_results.json').read_text());wanted=collections.defaultdict(set)
for t in manifest['tasks']:wanted[t['source']].add(t['name'])
sdir=A/'experiment_completion_round480_20261101/jobs/qwen35_automationbench_sentry_author_s111'
rows={};protocol={};bad={};mismatches={};duplicates={}
for label,files in [('main',[Path(p) for p in wanted]),('sentry',sorted(sdir.glob('attempt*.completed.jsonl')))]:
 rows[label]={};protocol[label]={};bad[label]=0;mismatches[label]=[];duplicates[label]=0
 for p in files:
  for x in stream(p):
   n=info(x).get('task_name')
   if label=='main' and n not in wanted[str(p)]:continue
   if not valid(x):bad[label]+=1;continue
   if n in rows[label]:duplicates[label]+=1;continue
   ar=x.get('_assertion_results')or[];included=[z for z in ar if not z.get('excluded')];score=sum(bool(z.get('passed')) for z in included)/len(included) if included else None
   if score is not None and abs(score-float(x['reward']))>1e-8:mismatches[label].append(n)
   t=x['timing']['generation'];perf=x.get('_perf')or{}
   rows[label][n]=dict(score=float(x['reward']),folder=str(p.parent),source=str(p),start=t['start'],end=t['end'],export_calls=perf.get('model_calls',0),truncated=bool(x.get('is_truncated')),stop=x.get('stop_condition'),excluded=sum(bool(z.get('excluded')) for z in ar),assertions=len(included),events=[],aux=collections.Counter(),event_types=collections.Counter())
   protocol[label][n]=dict(prompt=x.get('prompt'),tools=x.get('tool_defs'),initial_state=info(x).get('initial_state'),assertions=[{k:v for k,v in z.items() if k not in ('passed','excluded')} for z in ar])
 for folder in {Path(t['folder']) for t in rows[label].values()}:
  for x in stream(folder/'sampling_stages.jsonl'):
   n=x.get('scenario');t=rows[label].get(n)
   if t and t['folder']==str(folder) and t['start']<=datetime.fromisoformat(x['at']).timestamp()<=t['end']:t['events'].append(x)
  if label=='sentry':
   for x in stream(folder/'sentry_paper_round400.jsonl'):
    n=x.get('scenario');t=rows[label].get(n)
    if not t or not t['start']<=datetime.fromisoformat(x['at']).timestamp()<=t['end']:continue
    c=x.get('component');t['aux'][c]+=1
    if c=='official_sentry':t['event_types'][str((x.get('event')or{}).get('type'))]+=1
    else:
     u=x.get('usage')or{};t['aux']['input_tokens']+=u.get('prompt_tokens',0)or 0;t['aux']['output_tokens']+=u.get('completion_tokens',0)or 0
shared=sorted(set(rows['main'])&set(rows['sentry']))
def summarize(tasks,label):
 v=[rows[label][n] for n in tasks];events=[e for t in v for e in t['events']];aux=sum((t['aux'] for t in v),collections.Counter())
 return dict(n=len(v),mean=statistics.mean(t['score'] for t in v) if v else None,full=sum(t['score']==1 for t in v),truncated=sum(t['truncated'] for t in v),excluded=sum(t['excluded'] for t in v),trace_replies=len(events),export_calls=sum(t['export_calls'] for t in v),hidden_actor_calls=sum(max(0,len(t['events'])-t['export_calls']) for t in v),unclosed_tasks=sum(any(not e.get('natural_thought_close') and e.get('generated_tokens',0)>=65536 for e in t['events']) for t in v),physical_calls=sum(len(e.get('stages',[])) for e in events),actor_input=sum(e.get('physical_usage',{}).get('prompt_tokens',0) for e in events),actor_output=sum(e.get('physical_usage',{}).get('completion_tokens',0) for e in events),aux=dict(aux),event_types=dict(sum((t['event_types'] for t in v),collections.Counter())))
report=dict(at=time.time(),paired={l:summarize(shared,l) for l in rows},protocol_differences={k:[n for n in shared if protocol['main'][n][k]!=protocol['sentry'][n][k]] for k in ('prompt','tools','initial_state','assertions')},score_mismatches=mismatches,invalid=bad,duplicates_ignored=duplicates)
report['domains']={d:{l:summarize([n for n in shared if n.startswith(d+'.')],l) for l in rows} for d in ('sales','marketing','operations','support','finance','hr')}
cut=[n for n in shared if any(not e.get('natural_thought_close') and e.get('generated_tokens',0)>=65536 for e in rows['main'][n]['events'])]
report['main_cutoff_subset']={l:summarize(cut,l) for l in rows};report['without_main_cutoff']={l:summarize([n for n in shared if n not in set(cut)],l) for l in rows}
hidden=[n for n in shared if len(rows['sentry'][n]['events'])>rows['sentry'][n]['export_calls']]
report['hidden_repair_tasks']=len(hidden)
report['without_hidden_repairs']={l:summarize([n for n in shared if n not in set(hidden)],l) for l in rows}
report['largest_gaps']=[dict(task=n,main=rows['main'][n]['score'],sentry=rows['sentry'][n]['score'],main_unclosed=n in cut,main_source=rows['main'][n]['source'],sentry_source=rows['sentry'][n]['source']) for n in sorted(shared,key=lambda n:rows['sentry'][n]['score']-rows['main'][n]['score'],reverse=True)[:20]]
(D/'audit.json').write_text(json.dumps(report,indent=2))
(D/'task_metrics.json').write_text(json.dumps({l:{n:{k:v for k,v in t.items() if k!='events'} for n,t in v.items()} for l,v in rows.items()},indent=2))
print(json.dumps({k:v for k,v in report.items() if k not in ('domains','largest_gaps')},indent=2));print('DOMAINS',json.dumps({d:{l:(v['n'],v['mean'],v['full'],v['unclosed_tasks']) for l,v in x.items()} for d,x in report['domains'].items()}));print('EXAMPLES',json.dumps(report['largest_gaps'][:5]))
