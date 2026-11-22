"""Track full paired rosters without replacing seeds or selecting successful attempts."""
import json,time,sys
from pathlib import Path
R=Path('/cpfs01/pnx/power_agent');sys.path.insert(0,str(R));P=R/'artifacts/qwen35_evidence_priority_round593_20261114'
from scripts.assess_automation_tuning_round493 import outcomes

def read(f):
 try:return json.loads(f.read_text())
 except (OSError,ValueError):return {}
def scores(folder,bench):
 if bench=='skills':return {r['task']:float(r['reward']) for r in read(folder/'manifest.json').get('rows',[]) if r.get('valid') and r.get('reward') is not None}
 return {r['scenario_id']:(r['rounds_passed'],r['rounds_total']) for r in read(folder/'report.json').get('scenarios',[])}
def comparison(a,b,bench,n):
 common=set(a)&set(b)
 def avg(v):
  if not common:return None
  if bench=='skills':return sum(v[t] for t in common)/len(common)
  return sum(v[t][0] for t in common)/sum(v[t][1] for t in common)
 x,y=avg(a),avg(b);full=len(common)==n
 return dict(common=len(common),planned=n,fcd=x,control=y,status='above' if full and x>y else 'not_above' if full else 'pending')
def audit():
 result={}
 for bench,arms,n in [('skills',['no_error','no_loop','constant_intensity','temperature_only','presence_only'],81),('claw',['restore_loop','window2','fixed_strength','temperature_only','presence_only','random','periodic'],40)]:
  seeds={}
  for seed in [0,111,333]:
   if bench=='skills':
    fcd=P/(f'seed0_round605/jobs/skills_fcd_s0_round605' if seed==0 else 'skills_seed111_full599/jobs/skills_fcd_s111_round599' if seed==111 else 'jobs/skills_fcd_s333')
    base=P/(f'seed0_round605/jobs/skills_base_s0_round605' if seed==0 else 'skills_seed111_full599/jobs/skills_base_s111_round599' if seed==111 else 'jobs/skills_matched_static_s333')
   else:
    fcd=P/('seed0_round605/jobs/claw_fcd_s0_round605' if seed==0 else f'claw_final_repeat596/jobs/claw_fcd_s{seed}_round596')
    base=P/(f'environment_repair607/jobs/claw_base_s{seed}_round607' if seed in [0,111] else 'claw_base597/jobs/claw_base_s333_round597')
   fv,bv=scores(fcd,bench),scores(base,bench);controls={'base':comparison(fv,bv,bench,n)}
   for arm in arms:
    folder=P/(f'skills_followup598/jobs/skills_{arm}_s333_round598' if bench=='skills' and seed==333 else f'paired_controls608/jobs/{bench}_{arm}_s{seed}_round608')
    controls[arm]=comparison(fv,scores(folder,bench),bench,n)
   states=[v['status'] for v in controls.values()]
   seeds[seed]=dict(fcd_completed=len(fv),base_completed=len(bv),controls=controls,status='above_all' if all(s=='above' for s in states) else 'not_above_all' if 'not_above' in states else 'pending')
  result[bench]=dict(seeds=seeds,three_seed_requirement_met=all(v['status']=='above_all' for v in seeds.values()))
 auto={}
 for seed in [222,333,444]:
  fv={k:v['score'] for k,v in outcomes(P/f'jobs/auto_fcd_s{seed}').items()}
  controls={}
  for arm in ['base','no_error','no_loop','constant_intensity','temperature_only','presence_only','matched_static']:
   folder=P/(f'jobs/auto_matched_static_s{seed}' if arm=='matched_static' else f'remaining_bench_controls609/jobs/auto_{arm}_s{seed}_round609')
   values={k:v['score'] for k,v in outcomes(folder).items()}
   controls[arm]=comparison(fv,values,'skills',600)
  states=[v['status'] for v in controls.values()]
  auto[seed]=dict(fcd_completed=len(fv),controls=controls,status='above_all' if all(x=='above' for x in states) else 'not_above_all' if 'not_above' in states else 'pending')
 result['automation']=dict(seeds=auto,three_seed_requirement_met=all(v['status']=='above_all' for v in auto.values()))
 terminal={}
 for seed in [0,111,333]:
  folder=P/f'remaining_bench_controls609/jobs/tb_fcd_s{seed}_round609'
  fv=read(folder/'terminal_scores.json').get('scores',{});controls={}
  for arm in ['base','no_loop','no_error_trigger','no_adaptive','temperature_only','presence_only']:
   values=read(P/f'remaining_bench_controls609/jobs/tb_{arm}_s{seed}_round609/terminal_scores.json').get('scores',{})
   controls[arm]=comparison(fv,values,'skills',89)
  states=[v['status'] for v in controls.values()]
  terminal[seed]=dict(fcd_completed=len(fv),controls=controls,status='above_all' if all(x=='above' for x in states) else 'not_above_all' if 'not_above' in states else 'pending')
 result['tb21']=dict(seeds=terminal,three_seed_requirement_met=all(v['status']=='above_all' for v in terminal.values()),recipe='Original typed_adaptive_stall, independently paired from the Claw configuration transfer.')
 tb=read(P/'tb_capacity606/status.json')
 result['tb_claw_configuration_transfer']=dict(jobs=[{k:v for k,v in j.items() if k!='selected_outcomes'} for j in tb.get('jobs',[])],three_seed_requirement_met=False,scope='Single-seed transfer of the Claw recipe; separate from the original TB main recipe.')
 value=dict(at=time.time(),benchmarks=result,retention='Every completed seed is retained. No low-score seed replacement or best-attempt selection.')
 target=P/'paired_controls608/acceptance.json';tmp=target.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2));tmp.replace(target)
if __name__=='__main__':
 while True:
  try:audit()
  except Exception as e:print(type(e).__name__,str(e)[:100],flush=True)
  time.sleep(60)
