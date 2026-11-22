"""Retain pilot outcomes while dispatching all other formal tasks immediately."""
import json,os,time
from pathlib import Path
R=Path('/cpfs01/pnx/power_agent')
D=R/'artifacts/full_six_nodes_round538_20261106'
OLD=R/'artifacts/new_benchmarks_round537_20261106'
def read(p):return json.loads(p.read_text()) if p.exists() else {}
def reserved(bench,arm,task):
    if arm not in ('base','main'):return False
    tasks=read(OLD/'protocol.json')['deepswe_pilot_tasks'] if bench=='deepswe' else ['agriculture_007']
    return task in tasks
def adopt(j,bench):
    for task in j['tasks']:
        if not reserved(bench,j['arm'],task):continue
        source=OLD/bench/j['arm']/'tasks'/task
        for path in sorted(source.glob('outcome_*.json')):
            row=read(path)
            if row.get('valid'):
                target=Path(j['folder'])/'tasks'/task/'outcome_retained.json'
                target.parent.mkdir(parents=True,exist_ok=True)
                row=dict(row,retained_from=str(path),retained_at=time.time())
                temp=target.with_name(target.name+'.tmp-'+str(os.getpid()))
                temp.write_text(json.dumps(row,indent=2));temp.replace(target)
                break
def drained(bench):return (D/(bench+'_old_drained.json')).exists()
