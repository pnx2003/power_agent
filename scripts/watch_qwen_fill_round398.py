"""Measure real inference activity and resume infrastructure-missing queued jobs."""
import concurrent.futures
import datetime as dt
import json
from pathlib import Path
import subprocess
import time
import urllib.request
ROOT=Path('/cpfs01/pnx/power_agent');RUN=ROOT/'artifacts/qwen_gpu_fill_round398_20261027'
HOSTS=['http://127.0.0.1:18600','http://109.22.128.147:18600','http://109.22.128.160:18600']
OPENER=urllib.request.build_opener(urllib.request.ProxyHandler({}))
def alive(pid):
 try:return Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[0]!='Z'
 except FileNotFoundError:return False
def load(host):
 try:
  with OPENER.open(host+'/get_load',timeout=3) as r:rows=json.load(r)
  return dict(endpoint=host,active_requests=sum((x.get('num_reqs',0) or 0) for x in rows),waiting_requests=sum((x.get('num_waiting_reqs',0) or 0) for x in rows))
 except Exception as e:return dict(endpoint=host,error=type(e).__name__)
def main():
 controllers=json.loads((RUN/'controllers.json').read_text());tries={x['job']:0 for x in controllers};last_check=0
 while True:
  with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:loads=list(pool.map(load,HOSTS))
  record=dict(at=dt.datetime.now(dt.timezone.utc).isoformat(),loads=loads)
  try:
   record['gpu_utilization']=subprocess.check_output(['nvidia-smi','--query-gpu=index,utilization.gpu','--format=csv,noheader,nounits'],text=True,timeout=10).strip()
  except Exception as e:record['gpu_error']=str(e)[:150]
  if time.time()-last_check>60:
   jobs=[]
   for x in controllers:
    folder=ROOT/'artifacts/progress_exploration_round355_20261025/jobs'/x['job'];p=folder/'terminal_scores.json';v=json.loads(p.read_text()) if p.exists() else {};valid=v.get('valid',0)
    jobs.append(dict(job=x['job'],valid=valid,pid=x['pid'],alive=alive(x['pid'])))
    if valid<89 and not alive(x['pid']) and tries[x['job']]<2:
     tries[x['job']]+=1
     with (RUN/(x['job']+'.log')).open('a') as log:
      c=subprocess.Popen(['/cpfs01/pnx/miniconda3/envs/tb2.1/bin/python','-u',str(ROOT/'scripts/fill_qwen_gpu_round398.py'),'--job',x['job']],cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
     x['pid']=c.pid
   record['jobs']=jobs;last_check=time.time();(RUN/'controllers.json').write_text(json.dumps(controllers,indent=2))
  with (RUN/'utilization.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
  p=RUN/'utilization.json';tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(record,indent=2));tmp.replace(p)
  time.sleep(15)
if __name__=='__main__':main()
