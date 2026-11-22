"""Fill missing ablation controls under the existing six-request Skills lanes."""
from pathlib import Path
import subprocess
import sys
import time
import os
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.queue_skills_tuning_round416 import read,write,environment
from scripts.process_admission_round457 import admission_allowed
from scripts.report_skills_qualification_round460 import main as report
RUN=ROOT/'artifacts/skills_qualification_round460_20261101'
PY=ROOT/'artifacts/clawarena_team_env_round305/bin/python'
def main():
    extra=os.environ.get('SKILLS460_EXTRA_ONLY')=='1'
    jobs=read(RUN/'registration.json')['jobs']
    if extra:jobs=[j for j in jobs if j.get('extended_ablation')]
    children={};starts={};exits={};env=environment()
    deadline=read(ROOT/'artifacts/paper_skills_round458_20261101/registration.json')['admission_deadline']
    def done(j):return len({x['task'] for x in read(Path(j['folder'])/'manifest.json').get('rows',[]) if x.get('valid')})>=j['planned']
    while True:
        for name,(child,j) in list(children.items()):
            if child.poll() is not None:exits[name]=dict(code=child.returncode,at=time.time());del children[name]
        report();qualification=read(RUN/'summary.json')
        for j in jobs:
            name=j['id']
            if name in children or done(j) or starts.get(name,0)>=2:continue
            if time.time()>deadline or not admission_allowed():continue
            if name in exits and time.time()-exits[name]['at']<120:continue
            if j['phase']=='confirmation' and not any(g['model']==j['tag'] and g['stage']=='pilot' for g in qualification.get('qualified',[])):continue
            if sum(s['tag']==j['tag'] for _,s in children.values())>=(1 if extra else (2 if j['tag']=='qwen35' else 1)):continue
            with (RUN/(name+'.log')).open('a') as log:
                p=subprocess.Popen([str(PY),'-u',str(ROOT/'scripts/run_skills_research_round458.py'),'--job',j['spec']],cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
            children[name]=(p,j);starts[name]=starts.get(name,0)+1
        write(RUN/('extra_status.json' if extra else 'status.json'),dict(at=time.time(),active={n:p.pid for n,(p,_) in children.items()},starts=starts,exits=exits,completed=[j['id'] for j in jobs if done(j)],physical_lane_cap=6,admission_deadline=deadline))
        if time.time()>deadline and not children:break
        time.sleep(30)
if __name__=='__main__':main()
