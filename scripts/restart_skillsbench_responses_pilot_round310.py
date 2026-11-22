import json,os,shlex,subprocess
from pathlib import Path
from dotenv import load_dotenv
from agentbay import AgentBay
from loguru import logger
logger.remove()
ROOT=Path('/cpfs01/pnx/power_agent');D=ROOT/'artifacts/skillsbench_official_round310_20261019'
load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env');session=AgentBay().get(json.loads((D/'vm_probe.json').read_text())['session_id']).session
stop='''import os,signal
from pathlib import Path
for p in Path('/proc').glob('[0-9]*/cmdline'):
 try:
  args=p.read_bytes().split(bytes([0]));pid=int(p.parent.name)
  if b'/tmp/skillsbench-official/env/bin/bench' in args and any(x.endswith(b'-compat') for x in args):os.kill(pid,signal.SIGTERM)
 except (ProcessLookupError,FileNotFoundError,PermissionError):pass
'''
session.file_system.write_file('/tmp/skillsbench-official/stop_old_pilots.py',stop)
session.command.run('sudo python3 /tmp/skillsbench-official/stop_old_pilots.py; sudo docker ps -aq | xargs -r sudo docker rm -f >/dev/null',timeout_ms=30000)
session.file_system.upload_file(local_path=str(ROOT/'scripts/skillsbench_vm_relay_round310.py'),remote_path='/tmp/skillsbench-official/relay.py')
session.command.run("pgrep -f '^python3 /tmp/skillsbench-official/relay.py$' | xargs -r kill; nohup python3 /tmp/skillsbench-official/relay.py >/tmp/skillsbench-official/relay.log 2>&1 < /dev/null & echo $!",timeout_ms=15000)
print('Responses relay installed; old invalid protocol attempts stopped',flush=True)
