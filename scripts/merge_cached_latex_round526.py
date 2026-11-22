"""Merge disjoint missing-only shards under original cohort locks."""
import fcntl,json,os,subprocess,time
from pathlib import Path
R=Path('/cpfs01/pnx/power_agent');A=R/'artifacts';D=A/'qwen36_finish_repair_round526_20261106';PY=A/'clawarena_team_env_round305/bin/python'
def read(p):return json.loads(p.read_text()) if p.exists() else {}
def write(p,x):
 t=p.with_name(p.name+'.merge526.tmp');t.write_text(json.dumps(x,indent=2));t.replace(p)
def alive(p):
 s=read(p);pid=s.get('supervisor_pid');q=Path(f'/proc/{pid}/cmdline')
 return q.exists() and str(p).encode() in q.read_bytes().split(b'\0')
def valid(f):return {r['task']:r for r in read(f/'manifest.json').get('rows',[]) if r.get('valid') and r.get('reward') is not None}
def main():
 reg=read(D/'registration.json');children={};restarted=set();env=dict(os.environ,PYTHONPATH=str(R),AGENTBAY_LOG_LEVEL='CRITICAL',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
 for k in list(env):
  if k.lower() in ('http_proxy','https_proxy','all_proxy'):env.pop(k)
 while True:
  report=[];all_merged=True
  for origin in reg['origins']:
   f=Path(origin['folder']);jobs=[j for j in reg['jobs'] if j['origin']==str(f)];new={}
   for j in jobs:
    spec=read(Path(j['spec']));original=read(f/'job.json')
    for key in ('policy','seed','seed_tasks','progress_profile','skills509'):assert spec.get(key)==original.get(key),(j['id'],key)
    for task,row in valid(Path(j['folder'])).items():new.setdefault(task,row)
   old=valid(f);merged=dict(old)
   for task,row in new.items():merged.setdefault(task,row)
   acquired=False;adopted=[]
   with (f/'coordinator.lock').open('a') as lock:
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);acquired=True
    except BlockingIOError:pass
    if acquired:
     m=read(f/'manifest.json')
     for row in m.get('rows',[]):
      if row.get('valid') or row['task'] not in new:continue
      donor=new[row['task']];attempts=list(row.get('attempts',[]));seen={a.get('attempt_directory') for a in attempts}
      for a in donor.get('attempts',[]):
       if a.get('attempt_directory') not in seen:attempts.append(a);seen.add(a.get('attempt_directory'))
      row.update(donor);row.update(attempts=attempts,phase='terminal',reused_from_cached526=donor.get('attempt_directory'));adopted.append(row['task'])
     if adopted:write(f/'manifest.json',m)
     complete=all(len(valid(Path(j['folder'])))>=j['planned'] for j in jobs)
     flag=f/'stop_new_tasks_round433.json'
     if (complete or (D/'terminal.json').exists()) and read(flag).get('repair_round')==526:flag.unlink()
   source_now=valid(f)
   if any(task not in source_now for task in new):all_merged=False
   report.append(dict(folder=str(f),completed=len(merged),planned=len(read(f/'job.json')['tasks']),new_shard_valid=len(new),source_manifest_valid=len(source_now),adopted=adopted,controller_locked=not acquired,draining=(f/'stop_new_tasks_round433.json').exists()))
  write(D/'merged_status.json',dict(at=time.time(),origins=report,protocol='Union of disjoint tasks, first valid including zero; main/legacy reported separately. Original manifests are updated only under coordinator lock.'))
  # Once the split cohorts have drained, resume any parent queue that exhausted
  # its infrastructure retries before the recovered results were merged.
  if all(not r['draining'] for r in report):
   for name,script in [('qwen36_matched_skills_round519_20261105','queue_qwen36_matched_skills_round519.py'),('qwen36_legacy_skills_round522_20261105','queue_qwen36_legacy_skills_round522.py')]:
    directory=A/name
    if name in restarted or alive(directory/'queue_supervisor.json'):continue
    if all(len(valid(Path(j['folder'])))>=j['planned'] for j in read(directory/'registration.json').get('jobs',[])):continue
    with (D/(name+'_resume.log')).open('a') as log:
     p=subprocess.Popen([str(PY),str(R/'scripts/process_supervisor_round457.py'),'--state',str(directory/'cached526_resume_supervisor.json'),'--',str(PY),str(R/'scripts'/script)],cwd=R,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
    children[name]=p;restarted.add(name)
  for name,p in list(children.items()):
   if p.poll() is not None:p.wait();del children[name]
  if all_merged and all(len(valid(Path(j['folder'])))>=j['planned'] for j in reg['jobs']) and not children and all(not r['draining'] for r in report):break
  time.sleep(10)
 write(D/'merge_terminal.json',dict(at=time.time(),origins=report))
if __name__=='__main__':main()
