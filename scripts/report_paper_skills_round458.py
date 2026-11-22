"""Snapshot fresh official results and matched development comparisons."""
import csv
import json
from pathlib import Path
import time
ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'artifacts/paper_skills_round458_20261101'
def read(p):
    return json.loads(p.read_text()) if p.exists() else {}
def main():
    reg=read(RUN/'registration.json');state=read(RUN/'status.json');rows=[];values={}
    for j in reg['jobs']:
        p=Path(j['folder']);row=dict(id=j['id'],model=j['model'],kind=j['kind'],method=j['policy'],stage=j['phase'],completed=0,planned=j['planned'],passed=0,mean_reward=None,rounds_total=None,rounds_pass=None,active=j['id'] in state.get('active',{}),source=str(p))
        if j['kind']=='skills' or j.get('benchmark')=='skillsbench':
            scores={x['task']:x['reward'] for x in read(p/'manifest.json').get('rows',[]) if x.get('valid')}
            row.update(completed=len(scores),passed=sum(v==1 for v in scores.values()),mean_reward=sum(scores.values())/len(scores) if scores else None)
            if j['kind']=='skills' and j['phase']=='pilot':values[j['id'].split('_',1)[0],j['policy']]=scores
        elif j['benchmark']=='terminalbench':
            d=read(p/'terminal_scores.json');row.update(completed=d.get('valid',0),passed=d.get('passed',0))
        else:
            s=read(p/'report.json').get('scenarios',[])
            row.update(completed=len(s),rounds_total=sum(x['rounds_total'] for x in s),rounds_pass=sum(x['rounds_passed'] for x in s))
        rows.append(row)
    pairs=[]
    for (model,method),s in values.items():
        if not method.startswith('skills_') or 'static' in method:continue
        for control in ['fixed_base','skills_static458','skills_static_cold458','skills_static_action458','main_skills404']:
            b=values.get((model,control),{});tasks=sorted(s.keys()&b.keys())
            if tasks:pairs.append(dict(model=model,method=method,control=control,n=len(tasks),mean_delta=sum(s[t]-b[t] for t in tasks)/len(tasks),tasks=tasks))
    for row in rows:
        if row['kind']=='skills' and row['id'].startswith('qwen36_'):
            sup=read(RUN/('supplement_'+row['id']+'_supervisor.json'))
            row['active']|=bool(sup and sup.get('exit_code') is None)
    with (RUN/'experiment_progress.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    snapshot=dict(at=time.time(),results=rows,paired_development= pairs,notes='Incomplete development samples; no confirmation or full promotion yet.')
    (RUN/'progress_snapshot.json').write_text(json.dumps(snapshot,indent=2)+'\n')
    print(json.dumps([r for r in rows if r['kind']=='baseline'],indent=2))
if __name__=='__main__':main()
