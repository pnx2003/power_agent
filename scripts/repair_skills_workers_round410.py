"""Repair dependency transport in existing Skills VMs, leaving live agents alone."""
from pathlib import Path
import json,subprocess,concurrent.futures,time
ROOT=Path(__file__).resolve().parents[1];RUN=ROOT/'artifacts/skills_relay_repair_round410_20261029'
roots=['skills_resume_round389_20261027/local/jobs','skills_resume_round389_20261027/remote/jobs','glm_baselines_round403_20261027/jobs']
jobs=[]
for root in roots:
 for p in (ROOT/'artifacts'/root).glob('skillsbench*/retry_controller_round315.json'):
  d=json.loads(p.read_text())
  for name in d.get('worker_targets',[]):
   w=d.get('workers',{}).get(name,{})
   if w.get('phase')=='running' and w.get('session_id'):
    jobs.append((p.parent,name,('glm_' if 'glm_' in root else 'qwen_')+p.parent.name+'_'+name))

def repair(job):
 folder,worker,label=job
 log=RUN/(label+'.private.log');log.touch(mode=0o600)
 with log.open('a') as out:
  r=subprocess.run(['timeout','75s',str(ROOT/'artifacts/clawarena_team_env_round305/bin/python'),
   str(RUN/'repair_worker.py'),str(folder),worker,label],cwd=ROOT,stdout=out,stderr=out)
 f=RUN/(label+'.json');d=json.loads(f.read_text()) if f.exists() else dict(stage='timeout')
 return dict(job=folder.name,worker=worker,stage=d.get('stage'),result=d.get('stdout','')[:80],exit=r.returncode)
results=[]
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
 for d in ex.map(repair,jobs):
  results.append(d);print(json.dumps(d),flush=True)
  (RUN/'worker_repair_status.json').write_text(json.dumps(dict(at=time.time(),planned=len(jobs),completed=len(results),workers=results),indent=2))
