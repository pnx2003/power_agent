"""Check the existing AgentBay image against new benchmark requirements."""
import json, os, shlex, sys, time
from pathlib import Path

R = Path('/cpfs01/pnx/power_agent')
D = R / 'artifacts/new_benchmarks_round537_20261106'
sys.path.insert(0, str(R))
for key in list(os.environ):
    if key.lower() in ('http_proxy', 'https_proxy', 'all_proxy'):
        os.environ.pop(key)
os.environ['AGENTBAY_LOG_LEVEL'] = 'CRITICAL'

def save(value):
    p = D / 'agentbay_probe.json'
    p.with_suffix('.tmp').write_text(json.dumps(dict(at=time.time(), **value), indent=2))
    p.with_suffix('.tmp').replace(p)

def main():
    from loguru import logger
    logger.remove()
    from power_agent.agentbay_key_pool_round395 import install, PRIVATE
    from power_agent.agentbay_launch_round377 import launch_slot
    install()
    from agentbay import AgentBay, CreateSessionParams
    from agentbay._common.params.lifecycle_policy import LifecyclePolicy
    client = AgentBay(api_key=json.loads(PRIVATE.read_text())['keys'][0])
    save(dict(phase='creating'))
    with launch_slot():
        result = client.create(CreateSessionParams(image_id='imgc-0ab5tdsjesr71dh6e', policy_id='mpg-04poml0tun4ybnp3k',
            lifecycle_policy=LifecyclePolicy(idle_release_timeout=60, max_runtime=1000)))
    session = result.session
    if session is None:
        message = str(result.error_message or '')
        for key in json.loads(PRIVATE.read_text())['keys']:
            message = message.replace(key, '<key>')
        save(dict(phase='creation_failed', error=message[:700]))
        return
    (D / 'probe_session.json').write_text(json.dumps(dict(session_id=session.session_id)))
    code = r'''import subprocess,json,os
for k in list(os.environ):
 if k.lower() in ('http_proxy','https_proxy','all_proxy'):os.environ.pop(k)
out={}
def run(name,cmd,timeout=20):
 try:
  p=subprocess.run(cmd,shell=True,capture_output=True,text=True,timeout=timeout)
  out[name]={'returncode':p.returncode,'stdout':p.stdout[-7000:],'stderr':p.stderr[-1000:]}
 except subprocess.TimeoutExpired:out[name]={'error':'timeout'}
run('machine','uname -m; id; free -m; df -BG / /var/lib/docker')
run('docker','sudo -n docker version --format "{{.Server.Version}}"; sudo -n docker info --format "{{.DockerRootDir}}"; sudo -n docker compose version')
run('images','sudo -n docker image ls --format "{{.Repository}}:{{.Tag}}"')
run('tools','python3 --version; command -v uv; command -v node; command -v chromium; command -v ffmpeg; test -e /dev/kvm && echo KVM_AVAILABLE')
run('ecr','curl --noproxy "*" -I -sS --max-time 15 https://public.ecr.aws/v2/')
run('huggingface','curl --noproxy "*" -I -sS --max-time 15 https://huggingface.co/datasets/Marti844/SaaS-Bench-docker/resolve/main/mw-watcharr.tar')
print(json.dumps(out))'''
    save(dict(phase='probing', session_id=session.session_id))
    response = session.command.run('python3 -c ' + shlex.quote(code), timeout_ms=180000)
    if response.success:
        save(dict(phase='probed', session_id=session.session_id, checks=json.loads(response.output)))
    else:
        save(dict(phase='probe_failed', session_id=session.session_id))

if __name__ == '__main__':
    main()
