"""Enroll newly available replicas once; the pool then monitors every registered host."""
import json,os,signal,subprocess,time,urllib.request
from pathlib import Path
R=Path('/cpfs01/pnx/power_agent');P=R/'artifacts/qwen35_evidence_priority_round593_20261114';D=P/'replica_expansion602';PY=R/'artifacts/clawarena_team_env_round305/bin/python'
HOSTS=['109.22.128.144','109.22.128.150','109.22.128.139']
def read(p):
 try:return json.loads(p.read_text())
 except:return {}
def main():
 for key in list(os.environ):
  if key.lower() in ('http_proxy','https_proxy','all_proxy'):os.environ.pop(key)
 op=urllib.request.build_opener(urllib.request.ProxyHandler({}))
 while True:
  ready=[]
  for h in HOSTS:
   try:
    with op.open('http://'+h+':18600/v1/models',timeout=3) as r:models=json.load(r)
    if any(x.get('id')=='Qwen/Qwen3.5-35B-A3B' for x in models.get('data',[])):ready.append(h)
   except Exception:pass
  (D/'status.json').write_text(json.dumps(dict(at=time.time(),phase='waiting_for_model_service',ready=ready,hosts=HOSTS),indent=2))
  if ready:break
  time.sleep(20)
 state=read(P/'pool_supervisor.json');pid=state['supervisor_pid']
 if Path(f'/proc/{pid}').exists():
  os.kill(pid,signal.SIGTERM)
  for i in range(50):
   if not Path(f'/proc/{pid}').exists():break
   time.sleep(1)
  if Path(f'/proc/{pid}').exists():raise RuntimeError('Existing pool supervisor has not exited; preserve running service')
 env=dict(os.environ);env.update(PYTHONPATH=str(R))
 with (P/'pool_expansion602.log').open('ab') as log:
  p=subprocess.Popen([str(PY),str(R/'scripts/process_supervisor_round457.py'),'--state',str(P/'pool_supervisor.json'),'--',str(PY),str(R/'scripts/evidence_pool_round593.py')],cwd=R,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
 for i in range(40):
  s=read(P/'pool/status.json')
  if time.time()-s.get('at',0)<15 and all('http://'+h+':18600' in s.get('nodes',{}) for h in HOSTS):
   (D/'status.json').write_text(json.dumps(dict(at=time.time(),phase='enrolled',hosts=HOSTS,initial_ready=ready,pool_supervisor_pid=p.pid),indent=2));return
  time.sleep(2)
 raise RuntimeError('Expanded pool status not observed; inspect pool_expansion602.log')
if __name__=='__main__':
 main()
 # Keep the parent supervisor alive while its pool descendant serves work.
 while True:time.sleep(60)
