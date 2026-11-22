"""Original and infrastructure-repaired Claw results, with pending rows visible."""
import collections
import argparse
import json
from pathlib import Path
import sys
import time

R=Path('/cpfs01/pnx/power_agent')
sys.path.insert(0,str(R))
from scripts.independent_resume_round629 import read,write
from scripts.analyze_evidence_round593 import score_rows

D=R/'artifacts/claw_execution_audit_round630_20261122'
OLD=R/'artifacts/paper_confirmation_round628_20261121'


def report():
    selected=read(D/'dependency_repair/registration.json')['jobs']
    overrides={}
    repairs=[]
    for j in selected:
        original=score_rows(read(Path(j['original_folder'])/'job.json'))
        repaired=score_rows(read(Path(j['folder'])/'job.json'))
        task=j['tasks'][0]
        if task in repaired:
            overrides[j['original_id']]=repaired
        repairs.append(dict(original_id=j['original_id'],node=j['node'],task=task,seed=j['seed'],
            arm=j['arm'],complete=task in repaired,before=original.get(task),after=repaired.get(task),folder=j['folder']))
    totals={label:collections.defaultdict(lambda:[0.,0.]) for label in ['original','with_completed_repairs']}
    for j in read(OLD/'registration.json')['jobs']:
        if j['domain']!='claw':continue
        original=score_rows(read(Path(j['folder'])/'job.json'))
        for label,values in [('original',original),('with_completed_repairs',overrides.get(j['id'],original))]:
            for passed,total in values.values():
                v=totals[label][(j['arm'],j['seed'])]
                v[0]+=passed
                v[1]+=total
    rows=[]
    for arm in ['fcd','matched_static','random_timing']:
        value=dict(arm=arm)
        for label in totals:
            seeds={str(seed):dict(passed=p,total=t,score=p/t) for (a,seed),(p,t) in totals[label].items() if a==arm}
            value[label]=dict(seeds=seeds,mean=sum(v['score'] for v in seeds.values())/len(seeds))
        rows.append(value)
    result=dict(at=time.time(),completed_repairs=len(overrides),planned_repairs=len(selected),
        complete=len(overrides)==len(selected),rows=rows,repairs=repairs,
        interpretation='Original results are retained. Interim repaired means include all original outcomes with completed infrastructure reruns substituted; they remain provisional until every selected rerun is resolved. Valid low scores are retained. Precision630 changes are not included.')
    write(D/'dependency_repair/results.json',result)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--watch',action='store_true')
    args=parser.parse_args()
    deadline=max(read(D/'dependency_repair/nodes'/n/'queue.json')['deadline_epoch']
                 for n in ['153','155','140','154','147','local'])
    while True:
        r=report()
        print(json.dumps(dict(at=r['at'],completed=r['completed_repairs'],planned=r['planned_repairs'])),flush=True)
        if not args.watch or r['complete'] or time.time()>=deadline:
            break
        time.sleep(60)
