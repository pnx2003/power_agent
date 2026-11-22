"""Check the user's strict full-roster FCD > Base and component-removal criterion."""
import json
import time
from pathlib import Path
R=Path('/cpfs01/pnx/power_agent');P=R/'artifacts/qwen35_evidence_priority_round593_20261114'
def read(p):
 try:return json.loads(p.read_text())
 except (OSError,ValueError):return {}
def score(folder,bench):
 f=Path(folder)
 if bench=='claw':
  rs=read(f/'report.json').get('scenarios',[])
  if len(rs)!=40:return None
  return sum(r['rounds_passed'] for r in rs)/sum(r['rounds_total'] for r in rs)
 rs=[r for r in read(f/'manifest.json').get('rows',[]) if r.get('valid') and r.get('reward') is not None]
 return sum(r['reward'] for r in rs)/81 if len(rs)==81 else None

def check():
 result={}
 for bench,arms in [('claw',['restore_loop','window2','fixed_strength','temperature_only','presence_only','random','periodic']),('skills',['no_error','no_loop','constant_intensity','temperature_only','presence_only'])]:
  seeds=(333,444) if bench=='skills' else (222,333,444)
  ablation_seed=333 if bench=='skills' else 222
  if bench=='claw':
   fcd={s:score(P/f'claw_final_repeat596/jobs/claw_fcd_s{s}_round596','claw') for s in seeds}
   base={s:score(P/f'claw_base597/jobs/claw_base_s{s}_round597','claw') for s in seeds}
   static={s:score(P/f'jobs/claw_matched_static_s{s}','claw') for s in seeds}
   ablations={arm:score(P/f'claw_final_repeat596/jobs/claw_{arm}_s222_round596','claw') for arm in arms}
  else:
   fcd={s:score(P/f'jobs/skills_fcd_s{s}','skills') for s in seeds}
   base={s:score(P/f'jobs/skills_matched_static_s{s}','skills') for s in seeds}
   static=base
   ablations={arm:score(P/f'skills_followup598/jobs/skills_{arm}_s333_round598','skills') for arm in arms}
  comparisons={}
  for name,control in [('base',base),('static',static)]:
   ready=all(fcd[s] is not None and control[s] is not None for s in seeds)
   comparisons[name]=dict(status='pass' if sum(fcd.values())>sum(control.values()) else 'not_above' if ready else 'pending') if ready else dict(status='pending')
  for arm,value in ablations.items():
   ready=fcd[ablation_seed] is not None and value is not None
   comparisons[arm]=dict(status=('pass' if fcd[ablation_seed]>value else 'not_above') if ready else 'pending',seed=ablation_seed,control_score=value,fcd_score=fcd[ablation_seed])
  states=[r['status'] for r in comparisons.values()]
  result[bench]=dict(status='pass' if all(s=='pass' for s in states) else 'not_above' if 'not_above' in states else 'pending',fcd=fcd,base=base,static=static,comparisons=comparisons)
 p=P/'p0_acceptance597.json';tmp=p.with_suffix('.tmp597');tmp.write_text(json.dumps(dict(at=time.time(),criterion='Full-roster FCD strictly exceeds paired Base/static and every registered ablation/control. Claw uses paired222/333/444; Skills uses the user-directed333/444 follow-up. Component controls use matching seed222 for Claw and333 for Skills; stopped Skills222 remains retained separately.',benchmarks=result),indent=2));tmp.replace(p)
if __name__=='__main__':
 while True:
  check();time.sleep(60)
