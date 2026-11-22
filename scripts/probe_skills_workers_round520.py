"""Inspect missing Skills workers without changing agents or task results."""
import concurrent.futures,json,os,sys,time,shlex,collections
from pathlib import Path
R=Path('/cpfs01/pnx/power_agent');sys.path.insert(0,str(R));A=R/'artifacts';D=A/'skills_repair_round520_20261105';B=A/'exploration_window_round509_20261103/jobs'
for k in list(os.environ):
 if k.lower() in ('http_proxy','https_proxy','all_proxy'):os.environ.pop(k)
os.environ['AGENTBAY_LOG_LEVEL']='CRITICAL'
from power_agent.agentbay_key_pool_round395 import install,PRIVATE
install()
from agentbay import AgentBay
from loguru import logger
logger.remove()
KEY=json.loads(PRIVATE.read_text())['keys'][0]
CODE='''import json,subprocess,pathlib,time
out={}
def cmd(a,t=6):
 try:return subprocess.run(a,capture_output=True,text=True,timeout=t).stdout.strip()
 except Exception as e:return type(e).__name__
out['containers']=cmd(['sudo','docker','ps','--format','{{.Names}}|{{.Status}}'])
out['disk']=cmd(['df','--output=avail','-BG','/'])
for label,url in [('asset','http://skillsbench-runtime.local/verifier-tools.tar.gz'),('registry','http://skillsbench-registry.local/v2/library/node/manifests/20-slim')]:
 out[label]=cmd(['curl','--head','--silent','--max-time','4','--output','/dev/null','--write-out','%{http_code}','--proxy','http://127.0.0.1:18831',url])
out['relay']=cmd(['curl','--silent','--max-time','3','http://127.0.0.1:18811/health'])[:120]
logs=[]
for p in sorted(pathlib.Path('/tmp/skillsbench-official/jobs').glob('*.log'),key=lambda p:p.stat().st_mtime,reverse=True)[:2]:
 s=p.read_text(errors='replace')[-20000:];logs.append(dict(name=p.name,age=round(time.time()-p.stat().st_mtime),rc=p.with_suffix('.rc').read_text().strip() if p.with_suffix('.rc').exists() else None,signals={k:s.count(k) for k in ['ERROR','timed out','Downloading','Building','Agent','Verifier','EOF','ENOTEMPTY','no space','Connection','certificate']}))
out['logs']=logs
print(json.dumps(out))
'''
def probe(t):
 f,n,sid,phase,tasks=t;o=dict(folder=str(f),worker=n,session_id=sid,phase=phase,tasks=tasks,at=time.time())
 try:
  s=AgentBay(api_key=KEY).get(sid).session
  if s is None:return dict(o,error='session_unavailable')
  r=s.command.run('python3 -c '+shlex.quote(CODE),timeout_ms=25000)
  if r.success:o['live']=json.loads(r.output)
  else:o['error']='probe_failed'
 except Exception as e:o['error']=type(e).__name__
 return o
def main():
 ts=[]
 for model in ('qwen35','qwen36','glm'):
  for ph in ('pilot','confirmation','remaining'):
   f=B/f'{model}_skillsbench_coupled_recovery_{ph}_s111';p=f/'retry_controller_round315.json'
   if not p.exists():continue
   w=json.loads(p.read_text()).get('workers',{});rows=json.loads((f/'manifest.json').read_text())['rows']
   for n,v in w.items():
    tasks=[r['task'] for r in rows if not r.get('valid') and r.get('worker')==n]
    if v.get('session_id') and (v.get('phase') not in ('finished','drained_duplicate')):ts.append((f,n,v['session_id'],v.get('phase'),tasks))
 results=[]
 with concurrent.futures.ThreadPoolExecutor(max_workers=10) as pool:
  for out in pool.map(probe,ts):
   results.append(out);(D/'worker_probes.json').write_text(json.dumps(dict(at=time.time(),planned=len(ts),completed=len(results),rows=results),indent=2))
 print(json.dumps(dict(completed=len(results),errors=dict(collections.Counter(x.get('error') for x in results if x.get('error'))))))
if __name__=='__main__':main()
