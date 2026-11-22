"""Track unique TB tasks across the original and disjoint supplemental dispatches."""
import json,time
from pathlib import Path
from scripts.run_terminal_research_round335 import first_valid
P=Path('/cpfs01/pnx/power_agent/artifacts/qwen35_evidence_priority_round593_20261114');D=P/'tb_capacity606'
def read(p):
 try:return json.loads(p.read_text())
 except (OSError,ValueError):return {}
def main():
 while True:
  rows=[]
  for arm in ['fcd','matched_static']:
   original=P/f'jobs/tb_claw_transfer_{arm}_s222';extra=D/f'jobs/tb_capacity_{arm}_s222_round606';selected={}
   for folder in [original,extra]:
    m=read(folder/'terminal_manifest.json')
    if m:
     for t,r in first_valid(m).items():selected.setdefault(t,r)
   jobs=[read(f/'progress.json') for f in [original,extra]]
   rows.append(dict(arm=arm,completed=len(selected),planned=89,passed=sum(r['outcome_data']['raw_reward']==1 for r in selected.values()),active_trials=sum(j.get('active_trials',0) for j in jobs),selected_outcomes={t:r['outcome'] for t,r in selected.items()}))
  pool=read(P/'pool/status.json');nodes=pool.get('nodes',{});v=dict(at=time.time(),jobs=rows,ready_machines=sum(x.get('ready',False) for x in nodes.values()),native_active=sum(x.get('active',0) for x in nodes.values()),native_capacity=12*sum(x.get('ready',False) for x in nodes.values()),per_machine_limit=12)
  tmp=D/'status.tmp';tmp.write_text(json.dumps(v,indent=2));tmp.replace(D/'status.json')
  if all(r['completed']==89 for r in rows):return
  time.sleep(20)
if __name__=='__main__':main()
