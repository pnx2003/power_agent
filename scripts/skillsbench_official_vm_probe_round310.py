"""Prepare a real Docker VM for the unchanged BenchFlow runner."""
import json,os,time
from pathlib import Path
from datetime import datetime,timezone
from dotenv import load_dotenv
from agentbay import AgentBay,CreateSessionParams
from agentbay._common.params.lifecycle_policy import LifecyclePolicy
D=Path('/cpfs01/pnx/power_agent/artifacts/skillsbench_official_round310_20261019')
load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env')
for k in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','all_proxy'):os.environ.pop(k,None)
client=AgentBay();state={'at':datetime.now(timezone.utc).isoformat(),'phase':'creating_vm'}
def save(): (D/'vm_probe.json').write_text(json.dumps(state,ensure_ascii=False,indent=2)+'\n')
save()
result=client.create(CreateSessionParams(image_id='imgc-0a8urjagvd7gimsm3',policy_id='mpg-04poml0tun4ybnp3k',lifecycle_policy=LifecyclePolicy(idle_release_timeout=10,max_runtime=180)))
session=result.session
if session is None:raise RuntimeError('AgentBay did not return a session')
state.update(session_id=session.session_id,phase='vm_ready');save()
for _ in range(12):
 r=session.command.execute_command('nproc; free -m | head -2; command -v docker; command -v python3; command -v curl; sudo docker info --format "{{.ServerVersion}}" 2>/dev/null',timeout_ms=30000)
 if r.success:break
 time.sleep(5)
state['vm_readback']=r.output;state['phase']='readback';save()
print('VM readback saved',flush=True)
