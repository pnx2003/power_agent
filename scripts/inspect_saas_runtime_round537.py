"""Read the installed browser runtime's public feedback format."""
import json,os,sys,shlex
from pathlib import Path
R=Path('/cpfs01/pnx/power_agent');sys.path.insert(0,str(R))
for key in list(os.environ):
 if key.lower() in ('http_proxy','https_proxy','all_proxy'):os.environ.pop(key)
from loguru import logger
logger.remove()
from power_agent.agentbay_key_pool_round395 import install,PRIVATE
install()
from agentbay import AgentBay
D=R/'artifacts/new_benchmarks_round537_20261106'
s=AgentBay(api_key=json.loads(PRIVATE.read_text())['keys'][0]).get(json.loads((D/'saas_session.json').read_text())['session_id']).session
CODE=r'''import pathlib,json
p=pathlib.Path('/tmp/newbench537/env/lib/python3.13/site-packages/browser_use')
v=(p/'agent/message_manager/views.py').read_text();s=(p/'agent/message_manager/service.py').read_text()
a=s.index('def _update_agent_history_description');b=s.index('def _get_sensitive_data_description',a)
print(json.dumps({'views':v[:11000],'service':s[a:b]}))'''
if '--state' in sys.argv:
 CODE=r'''
 import pathlib,json
 p=pathlib.Path('/tmp/newbench537')
 out={name:(p/name).read_text(errors='replace')[-1000:] if (p/name).exists() else None for name in ['browser.ready','browser_probe.log','setup_supervisor.json','runtime.ready']}
 out['runs']={f.name:f.read_text(errors='replace')[-5000:] for f in sorted((p/'runs').glob('*.log'))[-2:]}
 print(json.dumps(out))
 '''
 import textwrap
 CODE=textwrap.dedent(CODE)
a=s.command.run('python3 -c '+shlex.quote(CODE),timeout_ms=30000)
(D/'browser_runtime_sources.json').write_text(a.output)
print(a.output[:12000])
