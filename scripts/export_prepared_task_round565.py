"""Persist the original prepared task image, never a running agent container."""
import json,os,sys,shlex,subprocess,time
from pathlib import Path
from urllib.parse import urlsplit,urlunsplit
import httpx
R=Path('/cpfs01/pnx/power_agent');sys.path.insert(0,str(R));D=R/'artifacts/qwen36_finish_repair_round526_20261106';PUBLIC=R/'artifacts/skillsbench_official_round312_20261019/public_downloads_round390';task='fix-build-agentops';sid='s-04pomiluqawxglrib';image='local/skillsbench-prepared425-'+task+':latest'
for k in list(os.environ):
 if k.lower() in ('http_proxy','https_proxy','all_proxy'):os.environ.pop(k)
os.environ['AGENTBAY_LOG_LEVEL']='CRITICAL'
from power_agent.agentbay_key_pool_round395 import install,PRIVATE
install()
from agentbay import AgentBay
from loguru import logger
logger.remove()
def status(**x):(R/'artifacts/qwen36_skills_phase_round560_20261110/task_image_export_status.json').write_text(json.dumps(dict(at=time.time(),**x),indent=2))
def main():
 manifest=D/'prepared_task_images.json'
 if manifest.exists() and task in json.loads(manifest.read_text()):status(phase='already_cached');return
 s=AgentBay(api_key=json.loads(PRIVATE.read_text())['keys'][0]).get(sid).session;assert s
 code="""from http.server import BaseHTTPRequestHandler,HTTPServer
import subprocess,shutil
class H(BaseHTTPRequestHandler):
 def log_message(self,*a):pass
 def do_GET(self):
  self.send_response(200);self.send_header('Content-Type','application/gzip');self.end_headers()
  save=subprocess.Popen(['docker','save',"""+repr(image)+"""],stdout=subprocess.PIPE,stderr=subprocess.DEVNULL)
  gzip=subprocess.Popen(['gzip','-1'],stdin=save.stdout,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL);save.stdout.close()
  try:shutil.copyfileobj(gzip.stdout,self.wfile,1024*1024)
  finally:gzip.stdout.close();gzip.wait();save.wait()
HTTPServer(('0.0.0.0',18870),H).serve_forever()
"""
 r=s.command.run('nohup sudo python3 -c '+shlex.quote(code)+' >/tmp/task-image-export526.log 2>&1 </dev/null & echo $!',timeout_ms=10000);assert r.success;pid=int(r.output.strip())
 try:
  link=s.get_link(protocol_type='https',port=18870);assert link.success;u=urlsplit(link.data);url=urlunsplit((u.scheme,u.netloc,u.path.rstrip('/')+'/image.tar.gz',u.query,u.fragment))
  name='task-env-'+task+'526.tar.gz';path=D/name;temp=path.with_suffix('.partial');status(phase='exporting_prepared_image',task=task,source_session=sid)
  with httpx.Client(trust_env=False,timeout=120,follow_redirects=True) as c:
   with c.stream('GET',url) as response:
    response.raise_for_status()
    with temp.open('wb') as f:
     for data in response.iter_bytes(1024*1024):f.write(data)
  subprocess.run(['gzip','-t',str(temp)],check=True);temp.replace(path)
  dest=PUBLIC/name
  if not dest.exists():dest.symlink_to(path)
  public=PUBLIC/'manifest.json';m=json.loads(public.read_text());m[name]=name;t=public.with_name('manifest.task526.tmp');t.write_text(json.dumps(m,indent=2));t.replace(public)
  m=json.loads(manifest.read_text()) if manifest.exists() else {};m[task]=dict(image=image,asset_url='http://skillsbench-runtime.local/'+name,bytes=path.stat().st_size,source_session=sid,scope='docker save of original prepared task image; no agent container commits, outcomes, histories or provider credentials');tmp_manifest=manifest.with_suffix('.publish565.tmp');tmp_manifest.write_text(json.dumps(m,indent=2));tmp_manifest.replace(manifest);status(phase='ready',task=task,bytes=path.stat().st_size)
 finally:
  s.command.run('sudo kill '+str(pid)+' 2>/dev/null || true',timeout_ms=10000)
if __name__=='__main__':main()
