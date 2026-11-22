"""Selected-first-valid, same-task Skills diagnosis; no experiment mutations."""
import collections,json,statistics,time
from pathlib import Path
from datetime import datetime,timezone,timedelta
R=Path('/cpfs01/pnx/power_agent');A=R/'artifacts';B=A/'exploration_window_round509_20261103/jobs';D=A/'qwen36_skills_diagnostic_round521_20261105';TZ=timezone(timedelta(hours=8))
def read(p):return json.loads(p.read_text()) if p.exists() else {}
def epoch(s):
 if not s:return None
 x=datetime.fromisoformat(s);return x.replace(tzinfo=TZ).timestamp() if x.tzinfo is None else x.timestamp()
def avg(v):return statistics.mean(v) if v else None
def med(v):return statistics.median(v) if v else None
def load(model,kind):
 folders=[B/f'{model}_skillsbench_coupled_recovery_{ph}_s111' for ph in ('pilot','confirmation','remaining')] if kind=='new' else [B/f'{model}_skillsbench_{kind}_full_s111']
 out={}
 for f in folders:
  phys=[json.loads(l) for l in (f/'physical_calls.jsonl').open()] if (f/'physical_calls.jsonl').exists() else []
  reps=[json.loads(l) for l in (f/'research_replies.jsonl').open()] if (f/'research_replies.jsonl').exists() else []
  for row in read(f/'manifest.json').get('rows',[]):
   if not row.get('valid') or row.get('reward') is None:continue
   valid=next((a for a in row.get('attempts',[]) if a.get('valid')),None)
   if not valid:continue
   p=Path(valid['attempt_directory']);res=read(p/'official_result.json');start=epoch(res.get('started_at'));end=epoch(res.get('finished_at'))
   calls=[x for x in phys if x.get('scenario')==row['task'] and (start is None or epoch(x['at'])>=start) and (end is None or epoch(x['at'])<=end)]
   replies=[x for x in reps if x.get('scenario')==row['task'] and (start is None or epoch(x['at'])>=start) and (end is None or epoch(x['at'])<=end)]
   timings=res.get('timing',{});usage=[x.get('usage') or {} for x in calls];outputs=[u.get('completion_tokens',0) for u in usage]
   recovered=[x for x in calls if (x.get('progress_plan') or {}).get('state',{}).get('active')];secs=[x['seconds'] for x in calls if x.get('seconds') is not None]
   out[row['task']]=dict(score=row['reward'],error_category=res.get('error_category'),error=res.get('error'),verifier_error=res.get('verifier_error'),timing=timings,tools=res.get('n_tool_calls'),tool_status=(res.get('trajectory_summary') or {}).get('tool_call_status_counts'),attempt=str(p),started_at=res.get('started_at'),finished_at=res.get('finished_at'),model=res.get('model'),api_error=res.get('api_error_info'),transport_error=res.get('transport_error_info'),model_calls=len(calls),failed_model_calls=sum(x.get('status')!=200 for x in calls),model_seconds=sum(secs),input_tokens=sum(u.get('prompt_tokens',0) for u in usage),output_tokens=sum(outputs),cached_tokens=sum((u.get('prompt_tokens_details') or {}).get('cached_tokens',0) for u in usage),call_seconds_median=med(secs),output_per_call=avg(outputs),max_reply_output=max(outputs,default=0),active_feedback_calls=len(recovered),feedback_kinds=dict(collections.Counter((x.get('progress_plan') or {}).get('state',{}).get('active_error_kind') for x in recovered)),reply_finish_reasons=dict(collections.Counter(x.get('finish_reason') for x in replies)),empty_replies=sum(not x.get('tool_calls') for x in replies),thought_parameters=dict(collections.Counter(str(x.get('parameters')) for x in calls)),endpoints=list({x.get('backend') for x in calls}))
 return out
def summary(v):
 rs=list(v.values());return dict(n=len(rs),reward=avg([r['score'] for r in rs]),full=sum(r['score']==1 for r in rs),errors=dict(collections.Counter(r['error_category'] for r in rs)),tools_mean=avg([r['tools'] for r in rs if r.get('tools') is not None]),agent_sec_mean=avg([r['timing'].get('agent_execution',0) for r in rs]),model_sec_mean=avg([r['model_seconds'] for r in rs]),model_calls=sum(r['model_calls'] for r in rs),failed_model_calls=sum(r['failed_model_calls'] for r in rs),output_tokens=sum(r['output_tokens'] for r in rs),active_feedback_calls=sum(r['active_feedback_calls'] for r in rs),finish_reasons=dict(sum((collections.Counter(r['reply_finish_reasons']) for r in rs),collections.Counter())))
def main():
 data={k:load('qwen36',k) for k in ('new','base','main')};tasks=set(data['new']);paired={k:summary({t:v[t] for t in tasks if t in v}) for k,v in data.items()};losses=[dict(task=t,new=data['new'][t],base=data['base'][t]) for t in tasks&set(data['base']) if data['new'][t]['score']<data['base'][t]['score']];wins=[dict(task=t,new=data['new'][t],base=data['base'][t]) for t in tasks&set(data['base']) if data['new'][t]['score']>data['base'][t]['score']]
 out=dict(at=time.time(),protocol='Only selected first-valid attempts; same completed Qwen3.6 tasks. Official VM naive timestamps interpreted as UTC+8; journals use explicitUTC. No outcome changes.',paired=paired,wins_vs_base=wins,losses_vs_base=losses,data=data)
 (D/'diagnostic.json').write_text(json.dumps(out,indent=2));print(json.dumps(dict(paired=paired,wins=[r['task'] for r in wins],losses=[r['task'] for r in losses]),indent=2))
if __name__=='__main__':main()
