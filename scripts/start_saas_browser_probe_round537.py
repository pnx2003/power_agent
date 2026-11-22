"""Verify the preinstalled Chrome instead of downloading another browser."""
import json,os,sys,shlex
from pathlib import Path
R=Path('/cpfs01/pnx/power_agent');D=R/'artifacts/new_benchmarks_round537_20261106';sys.path.insert(0,str(R))
for k in list(os.environ):
 if k.lower() in ('http_proxy','https_proxy','all_proxy'):os.environ.pop(k)
from loguru import logger
logger.remove()
from power_agent.agentbay_key_pool_round395 import install,PRIVATE
install()
from agentbay import AgentBay
s=AgentBay(api_key=json.loads(PRIVATE.read_text())['keys'][0]).get(json.loads((D/'saas_session.json').read_text())['session_id']).session
code='''import asyncio
from pathlib import Path
from browser_use import Browser
async def main():
 b=Browser(headless=True,disable_security=True,chromium_sandbox=False,executable_path='/usr/bin/google-chrome',enable_default_extensions=False,args=['--disable-dev-shm-usage'])
 try:
  await b.start()
  state=await b.get_browser_state_summary()
  Path('/tmp/newbench537/browser.ready').write_text('Chrome launch and browser-state extraction succeeded')
  Path('/tmp/newbench537/runtime.ready').touch()
 finally:await b.kill()
asyncio.run(main())
'''
s.file_system.write_file('/tmp/newbench537/browser_probe.py',code)
s.file_system.upload_file(local_path=str(R/'scripts/saas_agentbay_agent_round537.py'),remote_path='/tmp/newbench537/saas_agentbay_agent537.py')
result=s.command.run("pkill -f '^/tmp/newbench537/env/bin/python /tmp/newbench537/browser_probe.py$' || true; unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY; nohup /tmp/newbench537/env/bin/python /tmp/newbench537/browser_probe.py >/tmp/newbench537/browser_probe.log 2>&1 </dev/null &",timeout_ms=15000)
print(json.dumps(dict(started=bool(result.success))))
