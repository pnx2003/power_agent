"""Repair future build transports on worker VMs without touching running containers."""
import concurrent.futures
import json
import os
from pathlib import Path
import re
import sys
ROOT=Path('/cpfs01/pnx/power_agent');sys.path.insert(0,str(ROOT))
from dotenv import load_dotenv
load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env')
from power_agent.agentbay_key_pool_round395 import install
install()
from agentbay import AgentBay
BASE=ROOT/'artifacts/skills_resume_round389_20261027'
# TLS goes through the existing tunnel without mixing release/index versions
# from different apt mirrors in the HTTP metadata cache.
PATCH=r'''
import pathlib,re,json
root=pathlib.Path('/tmp/skillsbench-official/tasks');changed=[]
for p in root.glob('*/environment/Dockerfile'):
 s=p.read_text()
 if '# reliable transports round398' in s:
  p.write_text(s.replace('PIP_TRUSTED_HOST=skillsbench-cache.local,files.pythonhosted.org','PIP_TRUSTED_HOST="skillsbench-cache.local files.pythonhosted.org"').replace('http://skillsbench-cache.local/pypi/simple','https://mirrors.huaweicloud.com/repository/pypi/simple'));continue
 lines=s.splitlines(True);position=next((i+1 for i,l in enumerate(lines) if l.strip().upper().startswith('FROM ')),None)
 if position is None:continue
 setup="""# reliable transports round398
ENV PIP_INDEX_URL=https://mirrors.huaweicloud.com/repository/pypi/simple PIP_TRUSTED_HOST="skillsbench-cache.local files.pythonhosted.org" UV_INDEX_URL=https://mirrors.huaweicloud.com/repository/pypi/simple
RUN printf 'Acquire::Retries "5";\\nAcquire::http::Timeout "60";\\nAcquire::https::Timeout "60";\\n' > /etc/apt/apt.conf.d/80-retry-round398 && find /etc/apt -type f \\( -name '*.list' -o -name '*.sources' \\) -exec sed -i -e 's|http://deb.debian.org/debian|https://deb.debian.org/debian|g' -e 's|http://security.debian.org|https://security.debian.org|g' -e 's|http://archive.ubuntu.com|https://archive.ubuntu.com|g' -e 's|http://security.ubuntu.com|https://security.ubuntu.com|g' {} +
"""
 # Only Debian/Ubuntu task images use apt. Other tasks keep their own setup.
 if 'apt-get' in s:
  lines.insert(position,setup);s=''.join(lines)
  s=s.replace('https://mirrors.aliyun.com/pypi/simple','https://mirrors.huaweicloud.com/repository/pypi/simple').replace('https://pypi.tuna.tsinghua.edu.cn/simple','https://mirrors.huaweicloud.com/repository/pypi/simple')
  p.write_text(s);changed.append(p.parent.parent.name)
print(json.dumps(dict(patched=len(changed),tasks=changed)))
'''
def patch_one(item):
 role,policy,sid=item
 keyfile=Path('/cpfs01/pnx/.codex_lhy/agentbay_secondary_round394.json')
 key=json.loads(keyfile.read_text())['api_key'] if policy in ['ablate_adaptive_strength','ablate_precision_action'] else os.environ['AGENTBAY_API_KEY']
 try:
  client=AgentBay(api_key=key);s=client.get(sid).session
  if not s:return dict(session_id=sid,success=False,error='Session not found')
  remote='/tmp/repair-downloads-round398.py';q=s.file_system.write_file(remote,PATCH)
  import shlex
  r=s.command.run('sudo python3 '+shlex.quote(remote),timeout_ms=60000)
  return dict(role=role,policy=policy,session_id=sid,success=r.success and r.exit_code==0,stdout=r.stdout,stderr=r.stderr)
 except Exception as e:return dict(session_id=sid,success=False,error=str(e)[-250:])
def main():
 work={}
 for role in ['local','remote']:
  for d in (BASE/role/'jobs').iterdir():
   p=d/'retry_controller_round315.json'
   if not p.exists():continue
   policy=d.name.removeprefix('skillsbench_').removesuffix('_s111')
   for row in json.loads(p.read_text()).get('workers',{}).values():
    if row.get('session_id') and row.get('phase') in ['running','ready','installing','finished']:
     work[row['session_id']]=(role,policy,row['session_id'])
 with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:results=list(pool.map(patch_one,work.values()))
 out=ROOT/'artifacts/qwen_gpu_fill_round398_20261027/skills_download_repair.json';out.write_text(json.dumps(results,indent=2));print('patched',sum(x['success'] for x in results),'of',len(results),flush=True)
if __name__=='__main__':main()
