"""Inspect one proposed AgentBay image without starting benchmark tasks."""
import json
import os
from pathlib import Path
import shlex
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
for key in list(os.environ):
    if key.lower() in ['http_proxy', 'https_proxy', 'all_proxy']:
        os.environ.pop(key)
os.environ.update(AGENTBAY_KEY_IDS='9a2e2d,94825e,f16e72,600b0c,580916,798cc7', AGENTBAY_KEY_SOFT_CAP='64')
from loguru import logger
logger.remove()
logger.disable('agentbay')
from power_agent.agentbay_key_pool_round395 import install
install()
from agentbay import AgentBay, CreateSessionParams
from agentbay._common.params.lifecycle_policy import LifecyclePolicy

IMAGE = 'imgc-0ab5tdsjesr71dh6e'
OUT = ROOT / 'artifacts/image_probe_round429_20261030'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    keys = json.loads(Path('/cpfs01/pnx/.codex_lhy/agentbay_key_pool_round395.json').read_text())['keys']
    client = AgentBay(api_key=keys[0])
    result = dict(at=time.time(), image_id=IMAGE)
    session = None
    try:
        started = time.time()
        created = client.create(CreateSessionParams(image_id=IMAGE,
            labels={'experiment': 'image-probe-round429'},
            lifecycle_policy=LifecyclePolicy(idle_release_timeout=10, max_runtime=30)))
        result.update(created=bool(created.session), creation_seconds=time.time() - started)
        if not created.session:
            result['error'] = str(created.error_message)
            return
        session = created.session
        result['session_id'] = session.session_id
        (OUT / 'status.json').write_text(json.dumps(dict(result, phase='inspecting'), indent=2))
        code = '''import json,subprocess,os,shutil
from pathlib import Path
def run(args):
 try:
  r=subprocess.run(args,capture_output=True,text=True,timeout=25)
  return dict(rc=r.returncode,stdout=r.stdout[-20000:],stderr=r.stderr[-1200:])
 except Exception as e:return dict(error=type(e).__name__)
m={l.split()[0].rstrip(':'):int(l.split()[1]) for l in open('/proc/meminfo')}
x=dict(cpus=os.cpu_count(),ram_mb=m['MemTotal']//1024,swap_mb=m['SwapTotal']//1024,
 disk=dict(zip(['total','used','free'],shutil.disk_usage('/'))),
 os=Path('/etc/os-release').read_text(),
 tools={n:shutil.which(n) for n in ['docker','python3','uv','bench','harbor','tmux','chisel']},
 docker=run(['sudo','docker','info','--format','{{.ServerVersion}} {{.Driver}} {{.DockerRootDir}}']),
 images=run(['sudo','docker','image','ls','--format','{{.Repository}}:{{.Tag}}']),
 containers=run(['sudo','docker','ps','--format','{{.Names}}']),
 runtime={str(p):dict(exists=p.exists(),is_dir=p.is_dir()) for p in map(Path,[
 '/tmp/skillsbench-official','/tmp/skillsbench-official/ready','/tmp/skillsbench-official/env/bin/bench',
 '/tmp/skillsbench-official/runtime.tar.gz','/tmp/skillsbench-official/verifier-tools.tar.gz',
 '/tmp/skillsbench-official/tasks','/root/.cache/uv','/home/wuying/.cache/uv','/tmp/harbor-package-setup.ready'])},
 dirs={str(p):sorted(f.name for f in p.iterdir())[:100] if p.is_dir() else [] for p in map(Path,['/opt','/tmp','/home/wuying'])})
print(json.dumps(x))
'''
        response = session.command.run('sudo python3 -c ' + shlex.quote(code), timeout_ms=90000)
        result.update(command_success=bool(response.success), exit_code=response.exit_code)
        if response.success:
            result['inventory'] = json.loads(response.stdout)
        else:
            result['error'] = (response.stderr or response.stdout or '')[-1500:]
        images = result.get('inventory', {}).get('images', {}).get('stdout', '').splitlines()
        tasks = json.loads((ROOT / 'artifacts/skills_resume_round389_20261027/local/plan.json').read_text())['tasks']['skillsbench']
        tb = json.loads((ROOT / 'artifacts/tb_image_probe_round396.json').read_text())['coverage']['covered']
        result['coverage'] = dict(skills_cached=[t for t in tasks if 'local/skillsbench-' + t + ':latest' in images],
            tb_cached=[t for t, image in tb.items() if image.removeprefix('docker.io/').removeprefix('registry-1.docker.io/') in images],
            docker_image_count=len(images))
    finally:
        if session:
            result['deleted'] = bool(client.delete(session).success)
        (OUT / 'result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2))
        print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
