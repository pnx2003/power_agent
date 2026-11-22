"""Validate the two repaired download builds on an isolated VM without model calls."""
import os,sys,json,shlex,tarfile,subprocess,time,shutil
from pathlib import Path
R=Path('/cpfs01/pnx/power_agent');D=R/'artifacts/skills_environment_repair_round575_20261112/build_smoke';D.mkdir(exist_ok=True)
for k in list(os.environ):
 if k.lower() in ('http_proxy','https_proxy','all_proxy'):os.environ.pop(k)
os.environ.update(SKILLSBENCH_RUN_DIR=str(D),AGENTBAY_LOG_LEVEL='CRITICAL',SKILLSBENCH_RUNTIME_ASSET_PROXY='1',SKILLSBENCH_DOWNLOAD_PROXY_PORT='18849')
sys.path.insert(0,str(R))
from loguru import logger
logger.remove()
(D/'manifest.json').write_text(json.dumps(dict(rows=[dict(task=t,arm='thought05',phase='queued',valid=False) for t in ('fix-build-google-auto','pdf-excel-diff')])))
(D/'job.json').write_text(json.dumps(dict(policy='typed_adaptive_stall',seed=111)))
(D/'private').mkdir(exist_ok=True);(D/'runtime').mkdir(exist_ok=True)
secret=D/'private/network_proxy_round315.json';shutil.copyfile(R/'artifacts/qwen36_skills_phase_round560_20261110/mild_fcd/remaining/private/network_proxy_round315.json',secret);secret.chmod(0o600)
f=D/'runtime/chisel'
if not f.exists():f.symlink_to(R/'artifacts/qwen36_skills_phase_round560_20261110/mild_fcd/remaining/runtime/chisel')
from scripts import run_skillsbench_retry_round315 as helper
base=helper.base;client=base.AgentBay();session=None;tunnel=None
state=dict(at=time.time(),phase='starting',tasks=[])
def save():
 temp=D/'status.tmp';temp.write_text(json.dumps(state,indent=2));temp.replace(D/'status.json')
save()
try:
 session=base.create_vm(client,'thought05',0);state.update(session_id=session.session_id,phase='preparing');save()
 base.ensure_runtime_space(session);tunnel=helper.download_tunnel(session,'build-smoke575')
 session.file_system.write_file('/tmp/skills-smoke-docker-config575.json',json.dumps(dict(proxies=dict(default=dict(httpProxy='http://172.17.0.1:18831',httpsProxy='http://172.17.0.1:18831',noProxy=base.INTERNAL_NO_PROXY)))))
 session.file_system.write_file('/tmp/skills-smoke-daemon575.json',json.dumps({'registry-mirrors':['http://skillsbench-registry.local']}))
 session.file_system.write_file('/tmp/skills-smoke-proxy575.conf','[Service]\nEnvironment="HTTP_PROXY=http://127.0.0.1:18831"\nEnvironment="HTTPS_PROXY=http://127.0.0.1:18831"\nEnvironment="NO_PROXY=localhost,127.0.0.1"\n')
 base.command(session,'sudo mkdir -p /root/.docker /etc/systemd/system/docker.service.d; sudo cp /tmp/skills-smoke-docker-config575.json /root/.docker/config.json; sudo cp /tmp/skills-smoke-daemon575.json /etc/docker/daemon.json; sudo cp /tmp/skills-smoke-proxy575.conf /etc/systemd/system/docker.service.d/proxy.conf; sudo systemctl daemon-reload; sudo systemctl restart docker',timeout=60)
 session.file_system.write_file('/tmp/skills-build-transports-round398.py',(R/'scripts/skills_build_transports_round398.py').read_text())
 for task in ('fix-build-google-auto','pdf-excel-diff'):
  payload=next((R/'artifacts/skills_task_payloads_round410').glob('*/'+task+'.tar.gz'))
  base.upload(session,payload,'/tmp/skills-smoke-task575.tar.gz')
  base.command(session,'sudo mkdir -p /tmp/skillsbench-official; sudo tar -xzf /tmp/skills-smoke-task575.tar.gz -C /tmp/skillsbench-official; sudo python3 /tmp/skills-build-transports-round398.py',timeout=60)
  remote='/tmp/skills-smoke575-'+task
  script='sudo docker build --progress=plain -t local/skills-smoke575-'+task+' /tmp/skillsbench-official/tasks/'+task+'/environment >'+remote+'.log 2>&1; echo $? >'+remote+'.rc'
  base.command(session,'nohup bash -c '+shlex.quote(script)+' >/dev/null 2>&1 < /dev/null &')
  start=time.time();result=dict(task=task,started_at=start);state['tasks'].append(result);state['phase']='building';save()
  while time.time()-start<1500:
   out=base.command(session,'if test -f '+remote+'.rc; then cat '+remote+'.rc; else echo RUNNING; fi').strip()
   if out!='RUNNING':result.update(exit_code=int(out),seconds=time.time()-start);break
   time.sleep(10)
  else:result.update(error='build wait exceeded 25 minutes')
  if result.get('exit_code')!=0:
   # Retain diagnostics locally, suppress download URLs and layer identifiers.
   code='import pathlib,json,re; lines=pathlib.Path('+repr(remote+'.log')+').read_text(errors="replace").splitlines()[-40:]; print(json.dumps([re.sub(r"https?://[^\\s]+","<download URL>",l)[:300] for l in lines if not any(w in l.lower() for w in ("sha256","digest"))]))'
   result['log_tail']=json.loads(base.command(session,'python3 -c '+shlex.quote(code)))
  save()
 state['phase']='verified' if all(x.get('exit_code')==0 for x in state['tasks']) else 'needs_attention';save()
finally:
 if tunnel:tunnel.terminate()
 if session:
  client.delete(session);state['vm_released']=True;save()
