import os,json,urllib.request,time
from pathlib import Path
op=urllib.request.build_opener(urllib.request.ProxyHandler({}));out={}
try:
 req=urllib.request.Request('http://109.22.117.207:19851/v1/embeddings',data=json.dumps(dict(input=['test'],model='Qwen3-Embedding-4B')).encode(),headers={'Content-Type':'application/json'})
 with op.open(req,timeout=8) as r:d=json.load(r);out['embedding']=dict(status=r.status,count=len(d.get('data',[])))
except Exception as e:out['embedding']=repr(e)
z=[]
for p in Path('/proc').iterdir():
 if not p.name.isdigit():continue
 try:
  s=(p/'stat').read_text().split(') ')[1]
  if s.startswith('Z'):z.append(int(p.name))
 except (FileNotFoundError,ProcessLookupError,PermissionError):pass
out['zombies']=z;out['at']=time.time();Path('/cpfs01/pnx/power_agent/artifacts/experiment_completion_round480_20261101/remote_health.json').write_text(json.dumps(out,indent=2));print(out)
