"""Run the user's missing paper work and refresh tables as results arrive."""
import fcntl,json,os,subprocess,time
from pathlib import Path
R=Path('/cpfs01/pnx/power_agent');D=R/'artifacts/qwen35_paper_completion_round552_20261108';PY=R/'artifacts/clawarena_team_env_round305/bin/python'
def read(p):return json.loads(p.read_text()) if p.exists() else {}
def write(p,x):
 p.parent.mkdir(exist_ok=True,parents=True);t=p.with_suffix('.tmp552');t.write_text(json.dumps(x,indent=2));t.replace(p)
def progress(x):
 f=Path(x['folder'])
 if x['kind']=='skills':return sum(bool(r.get('valid')) and r.get('reward') is not None for r in read(f/'manifest.json').get('rows',[]))
 if x['kind']=='tb':return len(read(f/'terminal_scores.json').get('scores',{}))
 import clawarena_team.scoring.report as report
 root=R/'third_party/ClawArena/ClawArena-Team/data/clawarena-team/scenarios';rows,_=report.collect_scenario_metadata([f/'runs'])
 rows=[v for v in rows if v.get('finished_at') and {z['id'] for z in v.get('rounds',[])}=={z['id'] for z in read(root/v['scenario_id']/'questions.json')}]
 if rows:
  value,_=report.build_run_report(x['id'],rows);write(f/'report.json',value)
 return len(rows)
def main():
 import httpx
 env={k:v for k,v in os.environ.items() if k.lower() not in ('http_proxy','https_proxy','all_proxy')};env.update(PYTHONPATH=str(R),PYTHONUNBUFFERED='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',AGENTBAY_LOG_LEVEL='CRITICAL')
 reg=read(D/'registration.json');children={};starts={};retry={};last_progress={};stalls={};refresh=None;last_refresh=0;last_paper_count=-1
 def healthy(url):
  try:return httpx.get(url,timeout=3,trust_env=False).status_code==200
  except httpx.HTTPError:return False
 with (D/'queue.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  while True:
   model=False
   try:model=httpx.get(reg['endpoint']+'/v1/models',timeout=3,trust_env=False).json()['data'][0]['id']=='Qwen/Qwen3.5-35B-A3B'
   except Exception:pass
   embed=healthy('http://127.0.0.1:19851/health');gemma=healthy('http://127.0.0.1:18912/health')
   for key,p in list(children.items()):
    if p.poll() is not None:
     p.wait();del children[key];x=next(j for j in reg['jobs'] if j['id']==key);n=progress(x);stalls[key]=stalls.get(key,0)+1 if n==last_progress[key] else 0;retry[key]=time.time()+90
   used=sum(x['slots'] for x in reg['jobs'] if x['id'] in children);rows=[]
   for x in sorted(reg['jobs'],key=lambda z:(z['priority'],z['kind']!='skills')):
    key=x['id'];n=progress(x);live=key in children;deps=x['dependency'];ready=model and (not deps or 'embedding' not in deps or embed) and (not deps or 'gemma' not in deps or gemma)
    complete=n>=x['planned']-5;needs_attention=stalls.get(key,0)>=3
    if not complete and not live and ready and not needs_attention and (x['priority']==0 or all(progress(z)>=z['planned']-5 or z['id'] in children for z in reg['jobs'] if z['priority']==0)) and used+x['slots']<=reg['slots'] and time.time()>=retry.get(key,0):
     f=Path(x['folder']);j=read(Path(x['spec']))
     for marker in ['stop_experiment_round532.json','stop_new_tasks_round433.json']:
      p=f/marker
      if p.exists():p.rename(D/(f.name+'_'+marker+'.previous'))
     if x['kind']=='skills' and (f/'manifest.json').exists():
      m=read(f/'manifest.json')
      for row in m['rows']:
       if not row.get('valid'):row.update(phase='queued',error=None,attempt_limit=len(row.get('attempts',[]))+2)
      write(f/'manifest.json',m)
     with (f/'completion552.log').open('ab') as log:
      p=subprocess.Popen([str(PY),str(R/'scripts/process_supervisor_round457.py'),'--state',str(f/'completion552_supervisor.json'),'--',str(PY),str(R/'scripts'/x['runner']),'--job',x['spec']],cwd=R,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
     children[key]=p;last_progress[key]=n;starts[key]=starts.get(key,0)+1;live=True;used+=x['slots']
    rows.append(dict(id=key,kind=x['kind'],completed=n,planned=x['planned'],running=live,phase='complete' if complete else 'running' if live else 'needs_attention' if needs_attention else 'queued' if ready else 'waiting_for_service',starts=starts.get(key,0)))
   count=sum(x['completed'] for x in rows)
   if refresh is not None and refresh.poll() is not None:refresh.wait();refresh=None
   if refresh is None and count!=last_paper_count and time.time()-last_refresh>=300:
    with (D/'paper_refresh.log').open('ab') as log:refresh=subprocess.Popen(['/usr/bin/python',str(R/'scripts/refresh_paper_round552.py')],cwd=R,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log)
    last_paper_count=count;last_refresh=time.time()
   write(D/'status.json',dict(at=time.time(),phase='running',model_ready=model,embedding_ready=embed,gemma_ready=gemma,slots_used=used,slots_cap=reg['slots'],jobs=rows,paper_refresh_running=refresh is not None))
   if all(x['phase'] in ['complete','needs_attention'] for x in rows) and not children:
    if refresh is not None:refresh.wait()
    with (D/'paper_refresh.log').open('ab') as log:subprocess.run(['/usr/bin/python',str(R/'scripts/refresh_paper_round552.py')],cwd=R,env=env,stdout=log,stderr=log)
    write(D/'terminal.json',dict(at=time.time(),jobs=rows));break
   time.sleep(15)
if __name__=='__main__':main()
