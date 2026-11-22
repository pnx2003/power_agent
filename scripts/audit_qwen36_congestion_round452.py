from pathlib import Path
from datetime import datetime
import json,mmap,re,sys,time
sys.path.insert(0,'/cpfs01/pnx/power_agent')
from scripts.audit_tb_timeouts_round450 import read_outcome,execution_timing
R=Path('/cpfs01/pnx/power_agent/artifacts');p=R/'qwen36_tb21_main_round443_20261031/jobs/terminalbench_main_tb404_s111';scores=json.loads((p/'terminal_scores.json').read_text());manifest=json.loads((p/'terminal_manifest.json').read_text());old=json.loads((R/'main_timeout_recovery_round451_20261031/registration.json').read_text())['jobs']['qwen3.6']['job']['tasks']
loads=[json.loads(line) for line in (R/'ten_node_utilization_round447_20261031/load_samples.jsonl').open()]
def stamp(s):return datetime.fromisoformat(s.replace('Z','+00:00')).timestamp()
rows=[]
for task,score in scores['scores'].items():
 if score!=0:continue
 path=Path(scores['selected_outcomes'][task]);o=read_outcome(path);md=((o.get('actor_metadata')or{}).get('metadata')or{}).get('cumulative_mcmc_power',{});ex=execution_timing(path.parent/'result.json') or {};a=ex.get('started_at');b=ex.get('finished_at');elapsed=stamp(b)-stamp(a) if a and b else 0
 durations=[];rpc=path.parent/'physical-rpc.jsonl'
 if rpc.exists() and rpc.stat().st_size:
  with rpc.open('rb') as f,mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as mm:durations=[float(m[1]) for m in re.finditer(rb'"e2e_latency":\s*([0-9.eE+-]+)',mm)]
 data=o.get('physical_RPC')or{};pending=0;req=path.parent/'native_public_progress_requests_round225.jsonl';last=None
 if data.get('requests',0)>data.get('responses',0) and req.exists():
  for line in req.open('rb'):
   m=re.search(rb'"at":\s*"([^"]+)"',line[:200])
   if m:last=m[1].decode()
  if last and b:pending=max(0,stamp(b)-stamp(last))
 host='141' if '141:8000' in o.get('endpoint','') else '164';ls=[x['hosts'].get(host,{}).get('running') for x in loads if a and b and stamp(a)<=x['at']<=stamp(b)];ls=[v for v in ls if v is not None];budget=md.get('sampling_budget_sec') or elapsed;stop=md.get('sampler_stop_reason');timeout=stop in ['TimeoutError','CancelledError','SamplingBudgetExhausted'] or (o.get('original_exception')or{}).get('exception_type')=='AgentTimeoutError'
 longest=max(durations,default=0);total=sum(durations);fraction=total/elapsed if elapsed else 0;reasons=[]
 if timeout and pending>=60:reasons.append('model_request_pending_at_least60s_at_deadline')
 if timeout and longest>=120:reasons.append('single_completed_model_request_at_least120s')
 if timeout and fraction>=.5 and total>=120:reasons.append('model_service_time_at_least_half_of_agent_wall_time')
 if timeout and ls and max(ls)>=10 and (pending>0 or total>=120):reasons.append('observed_same_host_load_at_least10_during_timeout_trial')
 rows.append(dict(task=task,stop=stop,elapsed_sec=round(elapsed,2),model_service_sec=round(total,2),model_fraction=round(fraction,4),max_reply_sec=round(longest,2),pending_sec=round(pending,2),load_samples=len(ls),max_observed_host_load=max(ls,default=None),reasons=reasons,already_registered=task in old,selected=bool(reasons) or task in old,original_outcome=str(path)))
dest=R/'qwen36_congestion_review_round452_20261031';dest.mkdir(exist_ok=True);result=dict(at=time.time(),original_valid=scores['valid'],original_passed=scores['passed'],failure_tasks_reviewed=len(rows),original8_retained=True,causal_status='Evidence-based suspected congestion/response-delay cases, not proven causality; ordinary failed tasks excluded.',records=rows);(dest/'review.tmp').write_text(json.dumps(result,indent=2)+'\n');(dest/'review.tmp').replace(dest/'review.json')
print('NEW',[(x['task'],x['model_fraction'],x['max_reply_sec'],x['pending_sec'],x['reasons']) for x in rows if x['selected'] and not x['already_registered']]);print('COUNTS',{'reviewed':len(rows),'selected':sum(x['selected'] for x in rows),'additional':sum(x['selected'] and not x['already_registered'] for x in rows),'excluded':sum(not x['selected'] for x in rows)})
