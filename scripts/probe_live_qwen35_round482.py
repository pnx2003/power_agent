import json,urllib.request,time
from pathlib import Path
op=urllib.request.build_opener(urllib.request.ProxyHandler({}));out=dict(at=time.time(),services={})
for name,url in [('qwen35','http://127.0.0.1:18601/health'),('gemma','http://127.0.0.1:18902/health')]:
 try:
  with op.open(url,timeout=3) as r:out['services'][name]=r.status
 except Exception as e:out['services'][name]=str(e)
z=[]
for p in Path('/proc').iterdir():
 if not p.name.isdigit():continue
 try:
  parts=(p/'stat').read_text().split(') ')[1].split()
  if parts[0]=='Z':z.append(dict(pid=int(p.name),parent=int(parts[1])))
 except (FileNotFoundError,ProcessLookupError,PermissionError):pass
out['zombies']=z
Path('/cpfs01/pnx/power_agent/artifacts/qwen35_resume_round482_20261102/remote_health.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))
