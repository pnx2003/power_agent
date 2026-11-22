"""Install an unchanged BenchFlow runtime in the evaluation VM."""
import json,os,shlex,tarfile
from pathlib import Path
from dotenv import load_dotenv
from agentbay import AgentBay
ROOT=Path('/cpfs01/pnx/power_agent');D=ROOT/'artifacts/skillsbench_official_round310_20261019'
load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env')
for k in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','all_proxy'):os.environ.pop(k,None)
sid=json.loads((D/'vm_probe.json').read_text())['session_id'];client=AgentBay();session=client.get(sid).session
bundle=D/'runtime.tar.gz'
if not bundle.exists():
 with tarfile.open(bundle,'w:gz') as tar:
  tar.add('/root/.local/share/uv/python/cpython-3.13.12-linux-x86_64-gnu',arcname='python')
  tar.add('/usr/local/bin/uv',arcname='uv')
  tar.add('/cpfs01/pnx/skillsbench/experiments/sanity-tasks/hello-world',arcname='tasks/hello-world')
  tar.add('/cpfs01/pnx/skillsbench/tasks/3d-scan-calc',arcname='tasks/3d-scan-calc')
r=session.file_system.upload_file(local_path=str(bundle),remote_path='/tmp/skillsbench-official-runtime.tar.gz')
if not r.success:raise RuntimeError('Runtime upload failed')
script='''#!/bin/bash
set -eu
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
mkdir -p /tmp/skillsbench-official
cd /tmp/skillsbench-official
tar -xzf /tmp/skillsbench-official-runtime.tar.gz
chmod +x uv
sudo apt-get update
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y docker.io docker-compose-v2 ca-certificates
sudo usermod -aG docker wuying
sudo systemctl start docker
sudo docker info --format '{{.ServerVersion}}'
sudo docker compose version
./uv venv --python /tmp/skillsbench-official/python/bin/python3 /tmp/skillsbench-official/env
UV_LINK_MODE=copy ./uv pip install --python env/bin/python --index-url https://pypi.tuna.tsinghua.edu.cn/simple benchflow==0.6.9
sudo chown -R wuying:wuying /tmp/skillsbench-official
./env/bin/bench --version
printf READY > /tmp/skillsbench-official/ready
'''
session.file_system.write_file('/tmp/skillsbench-official-setup.sh',script)
command='nohup bash /tmp/skillsbench-official-setup.sh > /tmp/skillsbench-official-setup.log 2>&1 < /dev/null & echo $!'
r=session.command.run(command,timeout_ms=30000)
(D/'vm_setup_launch.json').write_text(json.dumps(dict(session_id=sid,success=r.success,exit_code=r.exit_code,output=r.stdout),indent=2)+'\n');print('VM runtime setup launched',r.success,flush=True)
