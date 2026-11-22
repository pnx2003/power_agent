"""Read-only audit of fixed main outcomes and current Sentry evaluation."""
import collections,json,statistics,time,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from power_agent.automationbench_feedback_round468 import Adapter,CONFIGS,failure
ROOT=Path('/cpfs01/pnx/power_agent');OUT=ROOT/'artifacts/sentry_main_audit_round484_20261102';A=ROOT/'artifacts';reports={};summaries={};paths={};examples={};main_manifest=json.loads((A/'automationbench_full_candidate_round470_20261101/selected_results.json').read_text());targets=collections.defaultdict(set)
for x in main_manifest['tasks']:targets[x['source']].add(x['name'])
def stream(p):
 with Path(p).open() as f:
  for line in f:
   if line.endswith('\n'):yield json.loads(line)
def info(x):
 v=x.get('info') or {};return json.loads(v) if isinstance(v,str) else v
def valid(x):return not x.get('error') and not (x.get('_debug') or {}).get('errors') and info(x).get('task_name')
def simplify(x):
 a=[r for r in x.get('_assertion_results',[]) if not r.get('excluded')];calc=sum(r['passed'] for r in a)/len(a) if a else None
 tools=[m for m in x.get('completion',[]) if m.get('role')=='tool'];d=x.get('_debug') or {};p=x.get('_perf') or {};u=x.get('_usage') or x.get('token_usage') or {}
 return dict(reward=float(x['reward']),recomputed=calc,full=float(x['reward'])==1,assertions=len(a),model_calls=p.get('model_calls'),tool_calls=p.get('tool_calls'),input_tokens=u.get('input_tokens'),output_tokens=u.get('output_tokens'),stop=x.get('stop_condition'),truncated=x.get('is_truncated'),empty=len(d.get('empty_responses',[])),tool_observations=len(tools),detected_errors=sum(failure(m.get('content','')) is not None for m in tools))
for label,files in [('main',list(targets)),('sentry',sorted((A/'experiment_completion_round480_20261101/jobs/qwen35_automationbench_sentry_author_s111').glob('attempt*.completed.jsonl')))]:
 vals={};dups=0;bad=collections.Counter();error_shapes=collections.Counter();error_examples=[];repair_examples=[]
 for path in files:
  for x in stream(path):
   name=info(x).get('task_name')
   if label=='main' and name not in targets[str(path)]:continue
   if not valid(x):bad[str(x.get('error') or (x.get('_debug') or {}).get('errors'))[:180]]+=1;continue
   if name in vals:dups+=1;continue
   vals[name]=simplify(x);paths[(label,name)]=str(path)
   for m in x.get('completion',[]):
    if m.get('role')!='tool':continue
    try:v=json.loads(m.get('content',''))
    except (ValueError,TypeError):continue
    if isinstance(v,dict) and ('error' in v or v.get('status_code',0) in [400,401,403,404,422,429,500,502,503,504]):
     error_shapes[str(sorted(v))+':'+str(failure(m.get('content','')))]+=1
     if len(error_examples)<5:error_examples.append(dict(task=name,output=v))
   if label=='main' and len(examples)<6:
    failed=[r for r in x.get('_assertion_results',[]) if not r.get('excluded') and not r.get('passed')]
    if vals[name]['detected_errors'] and failed:examples[name]=dict(score=x['reward'],last_messages=x.get('completion',[])[-4:],failed_assertions=failed)
 reports[label]=dict(n=len(vals),mean=100*statistics.mean(v['reward'] for v in vals.values()),full=sum(v['full'] for v in vals.values()),duplicates_ignored=dups,invalid_records=dict(bad),score_mismatches=sum(v['recomputed'] is not None and abs(v['reward']-v['recomputed'])>1e-8 for v in vals.values()),stops=dict(collections.Counter(v['stop'] for v in vals.values())),truncated=sum(bool(v['truncated']) for v in vals.values()),error_shapes=dict(error_shapes),error_examples=error_examples)
 for k in ['model_calls','tool_calls','input_tokens','output_tokens','detected_errors']:
  vs=[v[k] for v in vals.values() if v[k] is not None];reports[label][k]=dict(n=len(vs),mean=statistics.mean(vs) if vs else None)
 summaries[label]=vals
shared=set(summaries['main'])&set(summaries['sentry']);reports['paired']=dict(n=len(shared))
for label in ['main','sentry']:
 vals=[summaries[label][k] for k in shared];reports['paired'][label]=dict(mean=100*statistics.mean(v['reward'] for v in vals),full=sum(v['full'] for v in vals))
 for key in ['model_calls','tool_calls','input_tokens','output_tokens']:
  vs=[v[key] for v in vals if v[key] is not None];reports['paired'][label][key]=statistics.mean(vs) if vs else None
reports['paired']['domains']={}
for domain in ['sales','marketing','operations','support','finance','hr']:
 tasks=[t for t in shared if t.startswith(domain+'.')];reports['paired']['domains'][domain]=dict(n=len(tasks),**{label:dict(mean=100*statistics.mean(summaries[label][t]['reward'] for t in tasks),full=sum(summaries[label][t]['full'] for t in tasks)) for label in ['main','sentry']}) if tasks else {}
# Verify actual parameters and controller activity in selected primary source directories.
stages=collections.Counter();mismatch=[];active=collections.Counter();stage_count=0;trigger_tasks=set();thought_unclosed=0
for folder in {Path(p).parent for p in targets}:
 p=folder/'sampling_stages.jsonl'
 if not p.exists():continue
 for x in stream(p):
  if x.get('scenario') not in summaries['main']:continue
  plan=x.get('progress_plan') or {};phase=plan.get('thought_stage');stages[phase]+=1;stage_count+=1
  state=plan.get('state',{});active['active']+=bool(state.get('active'));active['public_error']+=bool(state.get('public_error'));active['loop']+=bool(state.get('repeated_action_output'));active['precision']+=state.get('active_error_kind')=='precision'
  if state.get('active'):trigger_tasks.add(x['scenario'])
  thought_unclosed+=not bool(x.get('natural_thought_close'))
  actual=x.get('stages',[])
  if actual and plan:
   if actual[0].get('parameters')!=plan.get('thought_parameters'):mismatch.append(dict(task=x['scenario'],which='thought',reply=x['reply_id']))
   if len(actual)>1 and actual[1].get('parameters')!=plan.get('action_parameters'):mismatch.append(dict(task=x['scenario'],which='action',reply=x['reply_id']))
reports['main_runtime']=dict(replies=stage_count,stages=dict(stages),activity=dict(active),tasks_with_recovery=len(trigger_tasks),parameter_mismatches=mismatch[:20],parameter_mismatch_count=len(mismatch),thought_unclosed=thought_unclosed)
events=collections.Counter();components=collections.Counter();eventsamples={};auxusage=collections.Counter();sentrydir=A/'experiment_completion_round480_20261101/jobs/qwen35_automationbench_sentry_author_s111'
for x in stream(sentrydir/'sentry_paper_round400.jsonl'):
 components[x.get('component')]+=1
 if x.get('component')=='official_sentry':
  event=x.get('event',{});typ=event.get('type');events[typ]+=1
  if typ not in eventsamples:eventsamples[typ]={k:v for k,v in event.items() if k not in ['objective','prompt','raw_output','raw_response']}
 for k in ['prompt_tokens','completion_tokens']:auxusage[k]+=x.get('usage',{}).get(k,0) or 0
reports['sentry_runtime']=dict(components=dict(components),events=dict(events),event_examples=eventsamples,all_recorded_aux_usage=dict(auxusage))
reports['at']=time.time();(OUT/'audit.json').write_text(json.dumps(reports,indent=2));(OUT/'main_case_examples.json').write_text(json.dumps(examples,indent=2));(OUT/'task_summary.json').write_text(json.dumps(summaries,indent=2))
print(json.dumps({k:v for k,v in reports.items() if k not in ['main','sentry','sentry_runtime']},indent=2))
for label in ['main','sentry']:print(label,json.dumps({k:v for k,v in reports[label].items() if k!='error_examples'}))
print('SENTRY_RUNTIME',json.dumps({k:v for k,v in reports['sentry_runtime'].items() if k!='event_examples'}))
print('ERROR_EXAMPLES',json.dumps(reports['main']['error_examples'])[:4200])
