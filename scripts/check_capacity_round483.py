"""Sample live inference occupancy and evaluation progress without submitting model work."""
import concurrent.futures,json,time,urllib.request,subprocess
from pathlib import Path
ROOT=Path('/cpfs01/pnx/power_agent');R=ROOT/'artifacts/resource_fill_round483_20261102';OP=urllib.request.build_opener(urllib.request.ProxyHandler({}));KEY=json.loads(Path('/cpfs01/pnx/.codex_lhy/glm145_probe_private.json').read_text())['key']
def probe(item):
 name,url=item
 try:
  req=urllib.request.Request(url+'/get_load',headers={'Authorization':'Bearer '+KEY} if name=='glm145' else {})
  with OP.open(req,timeout=4) as response:rows=json.load(response)
  if not rows:return name,dict(available=False)
  return name,dict(running=sum(x.get('running_details',{}).get('num_reqs',x.get('num_reqs',0)) for x in rows),waiting=sum(x.get('num_waiting_reqs',0) or 0 for x in rows),busy_replicas=sum(x.get('num_reqs',0)>0 for x in rows),replicas=len(rows))
 except OSError as e:return name,dict(error=str(e))
samples=[]
for i in range(4):
 with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:loads=dict(pool.map(probe,[('local','http://109.22.117.207:18600'),('qwen141','http://127.0.0.1:18600'),('glm145','http://109.22.128.145:8000')]))
 sample=dict(at=time.time(),loads=loads);samples.append(sample);print(json.dumps(sample),flush=True)
 if i<3:time.sleep(10)
print('GPU141',subprocess.run(['nvidia-smi','--query-gpu=index,utilization.gpu,memory.used','--format=csv,noheader'],capture_output=True,text=True).stdout)
jobs=[]
for j in json.loads((ROOT/'artifacts/qwen35_resume_round482_20261102/registration.json').read_text())['jobs']:
 if j['kind']!='automationbench':continue
 f=Path(j['folder']);spec=json.loads(Path(j['spec']).read_text());state=json.loads((f/'status.json').read_text());health={}
 try:
  with OP.open(f'http://127.0.0.1:{spec["port"]}/health',timeout=3) as response:health=json.load(response)
 except OSError:pass
 row=dict(id=j['id'],status=state,cap=health.get('cap_per_arm'),active=health.get('active'),peak=health.get('peak'));jobs.append(row);print(json.dumps(row))
zombies=[]
for p in Path('/proc').glob('[0-9]*/stat'):
 try:
  if p.read_text().rsplit(')',1)[1].split()[0]=='Z':zombies.append(int(p.parent.name))
 except FileNotFoundError:pass
report=dict(at=time.time(),samples=samples,jobs=jobs,zombies=zombies);(R/'live_verification.json').write_text(json.dumps(report,indent=2));print('ZOMBIES',len(zombies))
