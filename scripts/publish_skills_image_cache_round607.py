"""Stage unchanged prepared images in AgentBay's transfer store for direct download."""
import concurrent.futures,json,os,time,sys
from pathlib import Path
import httpx
R=Path('/cpfs01/pnx/power_agent');D=R/'artifacts/qwen35_evidence_priority_round593_20261114/environment_repair607'
sys.path.insert(0,str(R))
PRIVATE=D/'private';PRIVATE.mkdir(exist_ok=True,mode=0o700)
INDEX=PRIVATE/'objects.json'

def save(data):
 t=INDEX.with_suffix('.tmp');t.write_text(json.dumps(data,indent=2));t.chmod(0o600);t.replace(INDEX)

def main():
 for key in list(os.environ):
  if key.lower() in ('http_proxy','https_proxy','all_proxy'):os.environ.pop(key)
 os.environ['AGENTBAY_LOG_LEVEL']='CRITICAL'
 os.environ['AGENTBAY_API_KEY']=json.loads(Path('/cpfs01/pnx/.codex_lhy/agentbay_key_pool_round395.json').read_text())['keys'][0]
 from power_agent.agentbay_key_pool_round395 import install
 install()
 from agentbay import AgentBay
 s=AgentBay().get('s-04pomimjqxq7qpp7d').session
 ft=s.file_system._ensure_file_transfer();prefix=s.file_system.get_file_transfer_context_path();assert prefix
 index=json.loads(INDEX.read_text()) if INDEX.exists() else {'tasks':{}}
 index.update(session_id=s.session_id,context_id=ft._context_id)
 chunk=128*1024*1024
 for task in ('fix-build-agentops','latex-formula-extraction'):
  source=R/'artifacts/qwen36_finish_repair_round526_20261106'/('task-env-'+task+'526.tar.gz')
  row=index['tasks'].setdefault(task,dict(bytes=source.stat().st_size,parts=[]))
  if not row['parts']:
   row['parts']=[dict(offset=start,bytes=min(chunk,source.stat().st_size-start),path=prefix.rstrip('/')+'/'+task+'607-part'+str(start//chunk)) for start in range(0,source.stat().st_size,chunk)]
  save(index)
  def send(part):
   if part.get('uploaded'):return part
   client=AgentBay(api_key=s.agent_bay.api_key)
   for attempt in range(3):
    try:
     signed=client.context.get_file_upload_url(ft._context_id,part['path']);assert signed.success
     def blocks():
      with source.open('rb') as file:
       file.seek(part['offset']);left=part['bytes']
       while left:
        block=file.read(min(left,1024*1024));assert block;left-=len(block);yield block
     started=time.monotonic()
     with httpx.Client(timeout=300,trust_env=False) as http:
      response=http.put(signed.url,content=blocks(),headers={'Content-Length':str(part['bytes'])})
      assert response.status_code==200,'upload HTTP '+str(response.status_code)
     return dict(part,uploaded=True,upload_seconds=time.monotonic()-started)
    except Exception:
     if attempt==2:raise RuntimeError('Image cache part upload failed: '+task+' offset '+str(part['offset'])) from None
     time.sleep(3)
  with concurrent.futures.ThreadPoolExecutor(4) as executor:
   for part in executor.map(send,row['parts']):
    row['parts'][part['offset']//chunk]=part;save(index)
    print(json.dumps({'task':task,'uploaded_parts':sum(bool(p.get('uploaded')) for p in row['parts']),'parts':len(row['parts'])}),flush=True)
  row['ready']=True
  for part in row['parts']:
   signed=ft._context_svc.get_file_download_url(ft._context_id,part['path']);assert signed.success
   part.update(url=signed.url,url_at=time.time())
  save(index)
 # Keep signed direct URLs fresh while the image-repair campaign is active.
 while True:
  for row in index['tasks'].values():
   for part in row['parts']:
    signed=ft._context_svc.get_file_download_url(ft._context_id,part['path']);assert signed.success
    part.update(url=signed.url,url_at=time.time())
  index['at']=time.time();save(index)
  (D/'direct_cache_status.json').write_text(json.dumps({'at':time.time(),'tasks':{t:{'ready':r.get('ready',False),'parts':len(r['parts']),'uploaded':sum(bool(p.get('uploaded')) for p in r['parts'])} for t,r in index['tasks'].items()}},indent=2))
  time.sleep(900)
if __name__=='__main__':main()
