"""Give the active filesystem copy the download bandwidth; retain curl as fallback."""
import concurrent.futures,json,os,shlex,sys
from pathlib import Path
R=Path('/cpfs01/pnx/power_agent');sys.path.insert(0,str(R));D=R/'artifacts/qwen35_evidence_priority_round593_20261114/environment_repair607'
for k in list(os.environ):
 if k.lower() in ('http_proxy','https_proxy','all_proxy'):os.environ.pop(k)
os.environ['AGENTBAY_LOG_LEVEL']='CRITICAL';os.environ['AGENTBAY_API_KEY']=json.loads(Path('/cpfs01/pnx/.codex_lhy/agentbay_key_pool_round395.json').read_text())['keys'][0]
from power_agent.agentbay_key_pool_round395 import install
install()
from agentbay import AgentBay
folders=[R/'artifacts/qwen35_evidence_priority_round593_20261114'/x for x in ['skills_seed111_full599/jobs/skills_fcd_s111_round599','skills_followup598/jobs/skills_no_loop_s333_round598']]
files=[f for folder in folders for f in (folder/'image_restore607').glob('*.json') if json.loads(f.read_text()).get('phase')=='downloading']
def update(file):
 j=json.loads(file.read_text());task=j['task'];s=AgentBay().get(j['session_id']).session;local=file.with_suffix('.sh');text=local.read_text()
 needle=' if test "$pnx_restore_bytes" = '+str(json.loads((R/'artifacts/qwen36_finish_repair_round526_20261106/prepared_task_images.json').read_text())[task]['bytes'])+'; then break; fi\n'
 guard=' if test -f "$root/image.sdk608.part" && test "$(( $(date +%s) - $(stat -c %Y "$root/image.sdk608.part") ))" -lt 180; then sleep 5; continue; fi\n'
 if guard not in text:assert needle in text;text=text.replace(needle,needle+guard);local.write_text(text)
 remote='/tmp/skills-image-restore607-'+task;assert s.file_system.write_file(remote+'.sh',text).success
 code='''import os,signal,json
from pathlib import Path
root=ROOT
if json.load(open(root+'/status.json')).get('phase')=='downloading':
 parents=[]
 for f in Path('/proc').glob('[0-9]*/cmdline'):
  try:
   a=f.read_bytes().split(bytes([0]))
   if len(a)>1 and a[0].endswith(b'bash') and a[1].decode()==root+'.sh':parents.append(int(f.parent.name))
  except OSError:pass
 for f in Path('/proc').glob('[0-9]*/stat'):
  try:
   fields=f.read_text().rsplit(')',1)[1].split()
   if int(fields[1]) in parents:os.kill(int(f.parent.name),signal.SIGTERM)
  except (OSError,ValueError):pass
 for p in parents:
  try:os.kill(p,signal.SIGKILL)
  except ProcessLookupError:pass
'''.replace('ROOT',repr(remote))
 r=s.command.run('python3 -c '+shlex.quote(code)+'\nnohup bash '+shlex.quote(remote+'.sh')+' >'+shlex.quote(remote+'.log')+' 2>&1 </dev/null & echo adjusted',timeout_ms=15000)
 return dict(job=file.parent.parent.name,task=task,success=bool(r.success))
with concurrent.futures.ThreadPoolExecutor(3) as ex:results=list(ex.map(update,files))
(D/'duplicate_download_pause609.json').write_text(json.dumps(results,indent=2));print(json.dumps(results))
