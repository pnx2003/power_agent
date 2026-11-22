"""Refresh only the two image-preparation pilots; retain all official outcomes."""
import os,json,signal,time,concurrent.futures,subprocess,shlex
from pathlib import Path
R=Path('/cpfs01/pnx/power_agent');P=R/'artifacts/qwen35_evidence_priority_round593_20261114';D=P/'environment_repair607'
os.environ['AGENTBAY_LOG_LEVEL']='CRITICAL'
for k in list(os.environ):
 if k.lower() in ('http_proxy','https_proxy','all_proxy'):os.environ.pop(k)
os.environ['AGENTBAY_API_KEY']=json.loads(Path('/cpfs01/pnx/.codex_lhy/agentbay_key_pool_round395.json').read_text())['keys'][0]
import sys
sys.path.insert(0,str(R))
from power_agent.agentbay_key_pool_round395 import install
install()
from agentbay import AgentBay
folders=[P/'skills_seed111_full599/jobs/skills_fcd_s111_round599',P/'skills_followup598/jobs/skills_no_loop_s333_round598']
def update(folder):
 for file in (folder/'image_restore607').glob('*.json'):
  info=json.loads(file.read_text());task=info['task'];s=AgentBay().get(info['session_id']).session
  if info.get('phase')=='ready':continue
  local=file.with_suffix('.sh');script=local.read_text().replace('for pnx_restore_try in $(seq 1 15); do','pnx_restore_deadline=$((SECONDS + 28800))\nwhile test "$SECONDS" -lt "$pnx_restore_deadline"; do')
  local.write_text(script);remote='/tmp/skills-image-restore607-'+task
  assert s.file_system.write_file(remote+'.sh',script).success
  stop='''import os,signal,time,json
from pathlib import Path
name=SCRIPT
victims=[]
for f in Path('/proc').glob('[0-9]*/cmdline'):
 try:
  a=f.read_bytes().split(bytes([0]))
  if len(a)>1 and a[0].endswith(b'bash') and a[1].decode()==name:victims.append(int(f.parent.name))
 except OSError:pass
for pid in victims:
 try:os.kill(pid,signal.SIGTERM)
 except ProcessLookupError:pass
for f in Path('/proc').glob('[0-9]*/stat'):
 try:
  fields=f.read_text().rsplit(')',1)[1].split()
  if int(fields[1]) in victims:os.kill(int(f.parent.name),signal.SIGTERM)
 except (OSError,ValueError):pass
time.sleep(.3)
p=Path(ROOT)/'status.json';p.write_text(json.dumps(dict(phase='downloading',at=time.time())))
'''.replace('SCRIPT',repr(remote+'.sh')).replace('ROOT',repr(remote))
  result=s.command.run('python3 -c '+shlex.quote(stop)+'\nnohup bash '+shlex.quote(remote+'.sh')+' >'+shlex.quote(remote+'.log')+' 2>&1 </dev/null & echo refreshed',timeout_ms=15000)
  print(folder.name,task,result.success,flush=True)
with concurrent.futures.ThreadPoolExecutor(2) as ex:list(ex.map(update,folders))
# Controllers own only the two remaining image tasks in each pilot.
for folder in folders:
 st=json.loads((folder/'supervisor.json').read_text());pid=st['supervisor_pid']
 try:os.kill(pid,signal.SIGTERM)
 except ProcessLookupError:pass
started=time.monotonic()
while time.monotonic()-started<45:
 active=False
 for folder in folders:
  st=json.loads((folder/'supervisor.json').read_text());pid=st['supervisor_pid']
  try:active|=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[0]!='Z'
  except OSError:pass
 if not active:break
 time.sleep(1)
py=R/'artifacts/clawarena_team_env_round305/bin/python';env=dict(os.environ,PYTHONPATH=str(R)+':/cpfs01/pnx/terminal-bench-2-1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
rows=[]
for folder in folders:
 with (folder/'dispatch.log').open('ab') as log:
  child=subprocess.Popen([str(py),str(R/'scripts/process_supervisor_round457.py'),'--state',str(folder/'supervisor.json'),'--',str(py),str(R/'scripts/run_priority_job_round593.py'),'--job',str(folder/'job.json')],cwd=R,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
 rows.append(dict(job=folder.name,pid=child.pid,retained_valid=sum(bool(x.get('valid')) for x in json.loads((folder/'manifest.json').read_text())['rows'])))
(D/'wait_refresh607.json').write_text(json.dumps(dict(at=time.time(),jobs=rows,download_wait_seconds=28800),indent=2))
print(json.dumps(rows),flush=True)
