"""Refresh paired comparisons using existing controls without launching trials."""
import argparse
import csv
import datetime
import json
from pathlib import Path
import time

ROOT=Path('/cpfs01/pnx/power_agent')
OUT=ROOT/'artifacts/skillsbench_fast_recovery_round380_20261025'
SOURCES={
 'method':ROOT/'artifacts/progress_confirmation_round375_20261025/jobs/skills_typed_adaptive_stall_s111/manifest.json',
 'historical_base':ROOT/'artifacts/skillsbench_official_round312_20261019/manifest.json',
 'registered_base_existing_only':ROOT/'artifacts/research_supplement_round326_20261021/jobs/03_skillsbench_fixed_base_s111/manifest.json',
 'high_exploration_existing_only':ROOT/'artifacts/progress_confirmation_round375_20261025/jobs/skills_fixed_explore_s111/manifest.json',
}

def report():
    all_rows={k:json.loads(p.read_text())['rows'] for k,p in SOURCES.items()}
    eligible={r['task'] for r in all_rows['method']}
    valid={k:{r['task']:r for r in rows if r.get('valid') and r['task'] in eligible
              and (k!='historical_base' or r['arm']=='base')} for k,rows in all_rows.items()}
    method=valid['method']; comparisons={}
    for key,baseline in valid.items():
        if key=='method':continue
        tasks=sorted(method.keys()&baseline.keys()); n=len(tasks)
        comparisons[key]=dict(paired_n=n,
            method_mean_reward=sum(method[t]['reward'] for t in tasks)/n if n else None,
            baseline_mean_reward=sum(baseline[t]['reward'] for t in tasks)/n if n else None,
            wins=sum(method[t]['reward']>baseline[t]['reward'] for t in tasks),
            ties=sum(method[t]['reward']==baseline[t]['reward'] for t in tasks),
            losses=sum(method[t]['reward']<baseline[t]['reward'] for t in tasks))
    phases={}
    for row in all_rows['method']:phases[row['phase']]=phases.get(row['phase'],0)+1
    obj=dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
             method_valid=len(method),planned=len(eligible),task_phases=phases,
             valid_counts={k:len(v) for k,v in valid.items()},comparisons=comparisons,
             sources={k:str(p) for k,p in SOURCES.items()},
             historical_note='Historical and registered controls retain separate provenance; seeds and serving conditions may differ.',
             missing_policy='Invalid infrastructure outcomes excluded, valid zeros preserved; all paired results reported.')
    OUT.mkdir(exist_ok=True)
    tmp=OUT/'comparison.tmp';tmp.write_text(json.dumps(obj,indent=2)+'\n');tmp.replace(OUT/'comparison.json')
    with (OUT/'per_task.csv').open('w') as f:
        writer=csv.writer(f);writer.writerow(['task','method_phase']+list(valid))
        for row in sorted(all_rows['method'],key=lambda r:r['task']):
            task=row['task'];writer.writerow([task,row['phase']]+[v.get(task,{}).get('reward','') for v in valid.values()])
    return obj

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--watch',action='store_true');args=parser.parse_args()
    while True:
        result=report()
        if not args.watch:print(json.dumps(result));break
        time.sleep(30)
