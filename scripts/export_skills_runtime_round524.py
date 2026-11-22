"""Cache a ready BenchFlow environment from an idle worker, without task data."""
import concurrent.futures,json,os,shlex,subprocess,sys,time
from pathlib import Path
from urllib.parse import urlsplit,urlunsplit
import httpx
R=Path('/cpfs01/pnx/power_agent');sys.path.insert(0,str(R));A=R/'artifacts';D=A/'skills_image_audit_round524_20261105';PUBLIC=A/'skillsbench_official_round312_20261019/public_downloads_round390'
for k in list(os.environ):
 if k.lower() in ('http_proxy','https_proxy','all_proxy'):os.environ.pop(k)
os.environ['AGENTBAY_LOG_LEVEL']='CRITICAL'
from power_agent.agentbay_key_pool_round395 import install,PRIVATE
install()
from power_agent.skills_vm_pool_round376 import locked
from agentbay import AgentBay
from loguru import logger
logger.remove()
KEY=json.loads(PRIVATE.read_text())['keys'][0]
def save(**x):
 p=D/'runtime_export_status.json';t=p.with_suffix('.tmp');t.write_text(json.dumps(dict(at=time.time(),**x),indent=2));t.replace(p)
def command(s,c,t=15):
 r=s.command.run(c,timeout_ms=t*1000)
 if not r.success:raise RuntimeError('Source runtime command failed')
 return r.output.strip()
def main():
 if (D/'runtime_ready.json').exists():save(phase='cached');return
 candidates=[]
 for model in ('qwen36','qwen35','glm'):
  for kind in ('base_full','main_full','coupled_recovery_pilot','coupled_recovery_confirmation','coupled_recovery_remaining'):
   f=A/f'exploration_window_round509_20261103/jobs/{model}_skillsbench_{kind}_s111';p=f/'retry_controller_round315.json'
   if not p.exists():continue
   rows=json.loads((f/'manifest.json').read_text()).get('rows',[])
   for n,w in json.loads(p.read_text()).get('workers',{}).items():
    if w.get('phase')=='finished' and w.get('session_id') and not any(r.get('worker')==n and r.get('phase')=='running' for r in rows):candidates.append((f,w['session_id']))
 with locked() as pool:
  candidates=[(f,sid) for f,sid in candidates if pool['sessions'].get(sid,{}).get('owner') in (None,str(f),'primary-pool')]
 save(phase='finding_idle_runtime',candidates=len(candidates))
 def probe(t):
  f,sid=t
  try:
   s=AgentBay(api_key=KEY).get(sid).session
   if not s:return None
   code="test -f /tmp/skillsbench-official/ready && test -z \"$(sudo docker ps -q)\" && /tmp/skillsbench-official/env/bin/python -c 'from importlib.metadata import version; assert version(\"benchflow\")==\"0.6.3\"; print(\"READY524\")'"
   if 'READY524' in command(s,code):return (f,sid,s)
  except Exception:pass
  return None
 selected=None
 with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
  for result in pool.map(probe,candidates):
   if result is not None and selected is None:selected=result
 if selected is None:raise RuntimeError('No idle prepared worker found')
 f,sid,s=selected
 with locked() as pool:
  previous=pool['sessions'].get(sid,{}).get('owner')
  if previous not in (None,str(f),'primary-pool'):raise RuntimeError('Runtime source was reassigned')
  pool['sessions'].setdefault(sid,dict(source=str(f)))['owner']=str(D)
 server=None
 try:
  save(phase='packing_idle_runtime',source_session=sid)
  command(s,'mkdir -p /tmp/skillsbench-runtime-export524; nohup bash -c '+shlex.quote('nice -n 10 tar -I "gzip -1" -cf /tmp/skillsbench-runtime-export524/benchflow-env524.tar.gz -C /tmp/skillsbench-official env && touch /tmp/skillsbench-runtime-export524/done')+' >/tmp/skillsbench-runtime-export524/pack.log 2>&1 </dev/null & echo $!')
  for _ in range(90):
   if command(s,'test -f /tmp/skillsbench-runtime-export524/done && echo READY || true')=='READY':break
   time.sleep(2)
  else:raise RuntimeError('Ready runtime packaging did not complete')
  server=int(command(s,'nohup python3 -m http.server 18869 --bind 0.0.0.0 --directory /tmp/skillsbench-runtime-export524 >/tmp/skillsbench-runtime-export524/http.log 2>&1 </dev/null & echo $!'))
  link=s.get_link(protocol_type='https',port=18869)
  if not link.success:raise RuntimeError('Runtime export link unavailable')
  u=urlsplit(link.data);url=urlunsplit((u.scheme,u.netloc,u.path.rstrip('/')+'/benchflow-env524.tar.gz',u.query,u.fragment));path=D/'benchflow-env524.tar.gz';tmp=path.with_suffix('.partial')
  save(phase='transferring_runtime',source_session=sid)
  with httpx.Client(trust_env=False,timeout=60,follow_redirects=True) as client:
   with client.stream('GET',url) as resp:
    resp.raise_for_status();expected=resp.headers.get('content-length')
    with tmp.open('wb') as out:
     for data in resp.iter_bytes(1024*1024):out.write(data)
  if expected and tmp.stat().st_size!=int(expected):raise RuntimeError('Runtime archive transfer incomplete')
  tmp.replace(path)
  import tarfile
  with tarfile.open(path) as tar:
   assert any(m.name.startswith('env/lib/python3.13/site-packages/benchflow-0.6.3.dist-info/') for m in tar),'Expected BenchFlow runtime missing'
  PUBLIC.mkdir(exist_ok=True);dest=PUBLIC/path.name
  if not dest.exists():dest.symlink_to(path)
  manifest=PUBLIC/'manifest.json';data=json.loads(manifest.read_text()) if manifest.exists() else {};data[path.name]=path.name;t=manifest.with_suffix('.runtime524.tmp');t.write_text(json.dumps(data,indent=2));t.replace(manifest)
  ready=dict(at=time.time(),archive=str(path),asset_url='http://skillsbench-runtime.local/'+path.name,bytes=path.stat().st_size,benchflow_version='0.6.3',python_prefix='/tmp/skillsbench-official',python_minor='3.13',source_session=sid,scope='Python evaluation runtime only; no tasks, results, credentials, model prompts or relay keys.')
  (D/'runtime_ready.json').write_text(json.dumps(ready,indent=2));save(phase='ready',bytes=path.stat().st_size,source_session=sid)
 finally:
  if server:
   try:command(s,'kill '+str(server)+' 2>/dev/null || true')
   except Exception:pass
  with locked() as pool:
   if pool['sessions'].get(sid,{}).get('owner')==str(D):pool['sessions'][sid]['owner']=previous
if __name__=='__main__':main()
