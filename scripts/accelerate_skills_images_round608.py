"""Copy unchanged image bytes over the faster filesystem API beside resumable curl."""
import base64,concurrent.futures,json,os,shlex,sys,time,threading
from pathlib import Path
R=Path('/cpfs01/pnx/power_agent');sys.path.insert(0,str(R))
P=R/'artifacts/qwen35_evidence_priority_round593_20261114';D=P/'environment_repair607';LIMIT=threading.Semaphore(8)
for k in list(os.environ):
 if k.lower() in ('http_proxy','https_proxy','all_proxy'):os.environ.pop(k)
os.environ['AGENTBAY_LOG_LEVEL']='CRITICAL'
os.environ['AGENTBAY_API_KEY']=json.loads(Path('/cpfs01/pnx/.codex_lhy/agentbay_key_pool_round395.json').read_text())['keys'][0]
from power_agent.agentbay_key_pool_round395 import install
install()
from agentbay import AgentBay

def command(s,code):
 r=s.command.run('python3 -c '+shlex.quote(code),timeout_ms=15000)
 if not r.success:raise RuntimeError('Image transfer remote operation failed')
 return json.loads(r.stdout)

def transfer(file):
 info=json.loads(file.read_text());task=info['task'];s=AgentBay().get(info['session_id']).session
 root='/tmp/skills-image-restore607-'+task;target=root+'/image.sdk608.part';source=R/'artifacts/qwen36_finish_repair_round526_20261106'/('task-env-'+task+'526.tar.gz');size=source.stat().st_size
 prefix=command(s,'import json,os,shutil; p='+repr(target)+'; q='+repr(root+'/image.part')+'; shutil.copyfile(q,p) if not os.path.exists(p) and os.path.exists(q) else None; print(json.dumps(os.path.getsize(p) if os.path.exists(p) else 0))')
 started=time.monotonic();initial=prefix;progress=D/(file.parent.parent.name+'_'+task+'_api608.json')
 def upload(part):
  offset,length=part;name=root+'/sdk608-'+str(offset)
  with source.open('rb') as stream:stream.seek(offset);raw=stream.read(length)
  assert len(raw)==length
  with LIMIT:
   result=s.file_system.write_file(name,base64.b64encode(raw).decode())
  if not result.success:raise RuntimeError('Image API chunk transfer failed')
  return name,length
 with concurrent.futures.ThreadPoolExecutor(4) as ex:
  while prefix<size:
   pieces=[(off,min(2*1024*1024,size-off)) for off in range(prefix,min(prefix+8*1024*1024,size),2*1024*1024)]
   try:
    names=list(ex.map(upload,pieces))
    code='''import base64,os,json
p=TARGET
with open(p,'ab') as out:
 for name,length in PARTS:
  with open(name) as f:b=base64.b64decode(f.read())
  assert len(b)==length
  out.write(b);out.flush();os.unlink(name)
print(json.dumps(os.path.getsize(p)))
'''.replace('TARGET',repr(target)).replace('PARTS',repr(names))
    prefix=command(s,code)
   except Exception:
    time.sleep(5)
    prefix=command(s,'import os,json; print(json.dumps(os.path.getsize('+repr(target)+') if os.path.exists('+repr(target)+') else 0))')
    continue
   progress.write_text(json.dumps(dict(at=time.time(),task=task,bytes=prefix,total=size,elapsed=time.monotonic()-started,bytes_per_second=(prefix-initial)/max(1,time.monotonic()-started),phase='copying'),indent=2))
 # Publish only a complete, independently validated gzip stream. Curl keeps its
 # previous file descriptor, so it cannot append into this replacement file.
 script='gzip -t '+shlex.quote(target)+' && mv '+shlex.quote(target)+' '+shlex.quote(root+'/image.part')+' && echo ready >'+shlex.quote(root+'/sdk608.done')
 remote=root+'/publish608.sh';assert s.file_system.write_file(remote,script).success
 r=s.command.run('nohup bash '+shlex.quote(remote)+' >'+shlex.quote(root+'/sdk608.log')+' 2>&1 </dev/null & echo started',timeout_ms=15000);assert r.success
 progress.write_text(json.dumps(dict(at=time.time(),task=task,bytes=prefix,total=size,phase='validating_complete_copy'),indent=2))
 return task

def main():
 folders=[P/'skills_seed111_full599/jobs/skills_fcd_s111_round599',P/'skills_followup598/jobs/skills_no_loop_s333_round598']
 files=[f for folder in folders for f in (folder/'image_restore607').glob('*.json') if json.loads(f.read_text()).get('phase')=='downloading']
 with concurrent.futures.ThreadPoolExecutor(3) as ex:
  for task in ex.map(transfer,files):print('complete_copy',task,flush=True)
if __name__=='__main__':main()
