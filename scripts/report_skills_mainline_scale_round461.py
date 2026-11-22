"""Track matched common controls and each selected candidate's own ablations."""
import csv
import json
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.queue_skills_tuning_round416 import read,write
RUN=ROOT/'artifacts/skills_mainline_scale_round461_20261101'
def task_scores(folder):
    s={}
    for x in read(Path(folder)/'manifest.json').get('rows',[]):
        if x.get('valid') and x.get('reward') is not None:s.setdefault(x['task'],x['reward'])
    return s

def comparison(candidate,control,tasks):
    paired=sorted(set(tasks)&candidate.keys()&control.keys())
    complete=len(paired)==len(tasks)
    delta=sum(candidate[t]-control[t] for t in paired)/len(paired) if paired else None
    return dict(n=len(paired),complete=complete,mean_delta=delta,
        passed=complete and delta>0 and sum(candidate[t]==1 for t in tasks)>=sum(control[t]==1 for t in tasks))

def main():
    reg=read(RUN/'registration.json');jobs=reg['jobs'];values={j['id']:task_scores(j['folder']) for j in jobs};gates={};selections={}
    for tag in ['qwen35','qwen36']:
        pilot=[j for j in jobs if j['tag']==tag and j['phase']=='pilot'];common=[j for j in pilot if j['role']=='common'];candidates=[j for j in pilot if j['role']=='candidate']
        all_complete=all(len(values[j['id']])>=j['planned'] for j in common+candidates)
        eligible=[]
        for j in candidates:
            s=values[j['id']]
            if len(s)>=j['planned'] and common and all(comparison(s,values[b['id']],j['tasks'])['passed'] for b in common):eligible.append(j)
        eligible.sort(key=lambda j:(-sum(values[j['id']].values())/j['planned'],-sum(v==1 for v in values[j['id']].values()),j['policy']))
        selections[tag]=dict(complete=all_complete,selected=[j['policy'] for j in eligible[:2]])
        for phase in ['pilot','confirmation','full']:
            phase_jobs=[j for j in jobs if j['tag']==tag and j['phase']==phase];common=[j for j in phase_jobs if j['role']=='common']
            for j in [j for j in phase_jobs if j['role']=='candidate']:
                matched=[b for b in phase_jobs if b['role']=='matched_ablation' and b['owner']==j['policy']] if tag=='qwen35' else []
                checks=[dict(policy=b['policy'],**comparison(values[j['id']],values[b['id']],j['tasks'])) for b in common+matched]
                gates[j['id']]=dict(at=time.time(),tag=tag,policy=j['policy'],phase=phase,selected=j['policy'] in selections[tag]['selected'],
                    common_complete=all(x['complete'] for x in checks[:len(common)]),complete=all(x['complete'] for x in checks),
                    passed=j['policy'] in selections[tag]['selected'] and all(x['passed'] for x in checks),checks=checks)
    rows=[]
    for j in jobs:
        s=values[j['id']];rows.append(dict(id=j['id'],model=j['tag'],method=j['policy'],stage=j['phase'],role=j['role'],completed=len(s),planned=j['planned'],
            passed=sum(v==1 for v in s.values()),mean_reward=sum(s.values())/len(s) if s else None,source=j['folder']))
    write(RUN/'selection.json',selections);write(RUN/'gates.json',gates)
    write(RUN/'summary.json',dict(at=time.time(),qualified=[g for g in gates.values() if g['passed']],selections=selections,
        registered_jobs=len(jobs),completed_trajectories=sum(len(s) for s in values.values()),
        candidate_trajectories=sum(len(values[j['id']]) for j in jobs if j['role']=='candidate'),
        common_control_trajectories=sum(len(values[j['id']]) for j in jobs if j['role']=='common'),
        matched_ablation_trajectories=sum(len(values[j['id']]) for j in jobs if j['role']=='matched_ablation')))
    temp=RUN/'progress.tmp.csv'
    with temp.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    temp.replace(RUN/'progress.csv')
if __name__=='__main__':main()
