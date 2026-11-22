import json,os,shlex,uuid
from pathlib import Path
from dotenv import load_dotenv
from agentbay import AgentBay
from loguru import logger
logger.remove()
ROOT=Path('/cpfs01/pnx/power_agent');D=ROOT/'artifacts/skillsbench_official_round310_20261019'
load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env');client=AgentBay();session=client.get(json.loads((D/'vm_probe.json').read_text())['session_id']).session
session.command.run("pgrep -f '^python3 /tmp/skillsbench-official/relay.py$' | xargs -r kill",timeout_ms=10000)
key=uuid.uuid4().hex
session.file_system.upload_file(local_path=str(ROOT/'scripts/skillsbench_vm_relay_round310.py'),remote_path='/tmp/skillsbench-official/relay.py')
session.file_system.write_file('/tmp/skillsbench-official/relay.key',key+'\n')
r=session.command.run('nohup python3 /tmp/skillsbench-official/relay.py >/tmp/skillsbench-official/relay.log 2>&1 < /dev/null & echo $!',timeout_ms=30000)
link=session.get_link(protocol_type='https',port=18811)
if not link.success:raise RuntimeError('Could not establish existing AgentBay HTTP transport')
p=D/'vm_relay_private.json';p.write_text(json.dumps(dict(session_id=session.session_id,url=link.data,key=key),indent=2)+'\n');p.chmod(0o600)
install='cd /tmp/skillsbench-official && unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy; UV_LINK_MODE=copy ./uv pip install --python env/bin/python --index-url https://mirrors.aliyun.com/pypi/simple/ benchflow==0.6.9 && touch ready'
r=session.command.run('nohup bash -c '+shlex.quote(install)+' >/tmp/skillsbench-official/install-retry.log 2>&1 < /dev/null & echo $!',timeout_ms=30000)
print('Private AgentBay relay configured; official runtime install retry launched',flush=True)
