"""Read official model-scoped outputs and retain completed scores, including zero."""
import concurrent.futures,json,os,shlex,sys,time,threading
from pathlib import Path
R=Path('/cpfs01/pnx/power_agent');sys.path.insert(0,str(R))
ROOTS=[R/'artifacts/new_benchmarks_round537_20261106',R/'artifacts/full_six_nodes_round538_20261106']
def read(p):return json.loads(p.read_text()) if p.exists() else {}
def write(p,d):
 p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.recovery-'+str(threading.get_ident()));tmp.write_text(json.dumps(d,indent=2));tmp.replace(p)
def main():
 for k in list(os.environ):
  if k.lower() in ('http_proxy','https_proxy','all_proxy'):os.environ.pop(k)
 from power_agent.agentbay_key_pool_round395 import install,PRIVATE
 install()
 from agentbay import AgentBay
 from loguru import logger
 logger.remove();key=read(PRIVATE)['keys'][0]
 source="""import json,pathlib
rows=[]
# Existing controllers read the old root paths. Stage links before each run
# finishes, so valid completed tasks are immediately visible without a restart.
for script in pathlib.Path('/tmp/newbench537/runs').glob('*.sh'):
 root=script.with_suffix('');task=root.name.rsplit('-',1)[0].split('-',1)[1]
 root.mkdir(parents=True,exist_ok=True)
 for suffix in ('_r0.json','_r0_verify.json'):
  link=root/(task+suffix)
  if not link.exists() and not link.is_symlink():link.symlink_to(pathlib.Path('Qwen_Qwen3.5-35B-A3B')/link.name)
for rc in pathlib.Path('/tmp/newbench537/runs').glob('*.rc'):
 root=rc.with_suffix('')
 for a in root.glob('*/*_r0.json'):
  v=a.with_name(a.stem+'_verify.json')
  if not v.exists():continue
  agent=json.loads(a.read_text());verify=json.loads(v.read_text())
  for f in (a,v):
   link=root/f.name
   if not link.exists() and not link.is_symlink():link.symlink_to(f.relative_to(root))
  rows.append(dict(token=root.name,agent=str(a),verify=str(v),task=agent.get('task_id'),agent_status=agent.get('status'),steps=len(agent.get('trajectory',[])),verify_status=verify.get('status'),score=verify.get('score')))
print(json.dumps(rows))
"""
 def scan(item):
  folder,sid=item
  try:
   session=AgentBay(api_key=key).get(sid).session
   if not session:return
   out=session.command.run('python3 -c '+shlex.quote(source),timeout_ms=20000)
   if not out.success:return
   for row in json.loads(out.output):
    if not row.get('task'):continue
    arm=row['token'].split('-')[0];attempt=int(row['token'].rsplit('-',1)[1]);f=folder/'saas'/arm/'tasks'/row['task'];dest=f/f'outcome_{attempt}.json'
    if read(dest).get('valid'):continue
    valid=row['verify_status'] in ('PASS','FAIL') and row['steps']>0
    if not valid:continue
    f.mkdir(parents=True,exist_ok=True)
    for field in ('agent','verify'):
     result=session.file_system.download_file(remote_path=row[field],local_path=str(f/f'official_{field}_{attempt}.json'))
     if not result.success:raise RuntimeError('Official artifact download failed')
    write(f/f'raw_{attempt}.json',dict(agent=read(f/f'official_agent_{attempt}.json'),verify=read(f/f'official_verify_{attempt}.json')))
    write(dest,dict(at=time.time(),task=row['task'],arm=arm,valid=True,score=row['score'],verify_status=row['verify_status'],agent_status=row['agent_status'],trajectory_steps=row['steps'],recovered_official_output=True,session_id=sid))
  except Exception as e:
   write(ROOTS[1]/'result_recovery_last_error.json',dict(at=time.time(),type=type(e).__name__))
 while True:
  items=[]
  for folder in ROOTS:
   sessions=read(folder/'saas_worker_sessions.json')
   if not sessions:
    sid=read(folder/'saas_session.json').get('session_id');sessions={'original':sid} if sid else {}
   items.extend((folder,sid) for sid in set(sessions.values()))
  with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(scan,items))
  write(ROOTS[1]/'result_recovery_status.json',dict(at=time.time(),sessions=len(items),valid=sum(read(f).get('valid',False) for root in ROOTS for f in root.glob('saas/*/tasks/*/outcome_*.json'))))
  time.sleep(30)
if __name__=='__main__':main()
