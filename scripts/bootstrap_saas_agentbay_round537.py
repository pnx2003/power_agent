"""Prepare an isolated AgentBay SaaS pilot with the original applications."""
import json, os, shlex, sys, tarfile, time
from pathlib import Path
R=Path('/cpfs01/pnx/power_agent');D=R/'artifacts/new_benchmarks_round537_20261106'
sys.path.insert(0,str(R))
for key in list(os.environ):
    if key.lower() in ('http_proxy','https_proxy','all_proxy'):os.environ.pop(key)
os.environ['AGENTBAY_LOG_LEVEL']='CRITICAL'

def save(**value):
    p=D/'saas_setup.json';t=p.with_suffix('.tmp');t.write_text(json.dumps(dict(at=time.time(),**value),indent=2));t.replace(p)

def main():
    from loguru import logger
    logger.remove()
    from power_agent.agentbay_key_pool_round395 import install,PRIVATE
    from power_agent.agentbay_launch_round377 import launch_slot
    install()
    from agentbay import AgentBay,CreateSessionParams
    from agentbay._common.params.lifecycle_policy import LifecyclePolicy
    client=AgentBay(api_key=json.loads(PRIVATE.read_text())['keys'][0])
    record=D/'saas_session.json'
    session=client.get(json.loads(record.read_text())['session_id']).session if record.exists() else None
    if session is None:
        save(phase='creating')
        with launch_slot():
            result=client.create(CreateSessionParams(image_id='imgc-0ab5tdsjesr71dh6e',policy_id='mpg-04poml0tun4ybnp3k',
                lifecycle_policy=LifecyclePolicy(idle_release_timeout=60,max_runtime=1000)))
        session=result.session
        if session is None:save(phase='creation_failed');return
        record.write_text(json.dumps(dict(session_id=session.session_id)))
    def command(text,timeout=120):
        result=session.command.run(text,timeout_ms=timeout*1000)
        if not result.success or getattr(result,'exit_code',0):raise RuntimeError('SaaS preparation command failed: '+str(result.output)[-700:])
        return result.output
    def upload(source,target):
        result=session.file_system.upload_file(local_path=str(source),remote_path=target)
        if not result.success:raise RuntimeError('SaaS preparation upload failed')
    save(phase='packing_runtime',session_id=session.session_id)
    runtime=D/'python313.tar.gz'
    if not runtime.exists():
        with tarfile.open(runtime,'w:gz',compresslevel=1) as stream:
            stream.add('/cpfs01/pnx/terminal-bench-2-1/pnx/cache/cpython-3.13.9-linux-x86_64-gnu',arcname='python313')
    source=D/'saas-source.tar.gz'
    with tarfile.open(source,'w:gz',compresslevel=1) as stream:
        for child in sorted((R/'third_party/SaaS-Bench').iterdir()):
            if child.name not in ('.git','.env','docker'):
                stream.add(child,arcname='SaaS-Bench/'+child.name)
        # Source templates, documentation and image registry only; not 54GB archives.
        for child in sorted((R/'third_party/SaaS-Bench/docker').iterdir()):
            if child.name!='images':stream.add(child,arcname='SaaS-Bench/docker/'+child.name)
    command('mkdir -p /tmp/newbench537')
    for path,target in [(runtime,'python313.tar.gz'),(source,'source.tar.gz'),
                        (Path('/cpfs01/pnx/terminal-bench-2-1/pnx/cache/uv-x86_64-unknown-linux-gnu/uv'),'uv'),
                        (R/'scripts/process_supervisor_round457.py','supervisor.py')]:
        save(phase='uploading_runtime',file=target,session_id=session.session_id)
        upload(path,'/tmp/newbench537/'+target)
    command('tar -xzf /tmp/newbench537/python313.tar.gz -C /tmp/newbench537 && tar -xzf /tmp/newbench537/source.tar.gz -C /tmp/newbench537 && chmod +x /tmp/newbench537/uv',180)
    setup='''#!/bin/bash
set -e
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
cd /tmp/newbench537
export PATH=/tmp/newbench537/python313/bin:$PATH
export UV_HTTP_TIMEOUT=120 UV_CONCURRENT_DOWNLOADS=4
./uv venv --python ./python313/bin/python3.13 env
./uv pip install --python env/bin/python --index-url https://mirrors.aliyun.com/pypi/simple -e ./SaaS-Bench socksio scipy numpy
env/bin/python -m playwright install chromium
touch /tmp/newbench537/runtime.ready
'''
    script=D/'saas-setup.sh';script.write_text(setup);upload(script,'/tmp/newbench537/setup.sh')
    command('nohup /tmp/newbench537/python313/bin/python3.13 /tmp/newbench537/supervisor.py --state /tmp/newbench537/setup_supervisor.json -- bash /tmp/newbench537/setup.sh >/tmp/newbench537/setup.log 2>&1 </dev/null &')
    save(phase='installing_runtime',session_id=session.session_id)
    for name in ['mw-grocy.tar','mw-recipya.tar']:
        path=R/'third_party/SaaS-Bench/docker/images'/name
        while not path.exists():time.sleep(10)
        save(phase='uploading_app',app=name,session_id=session.session_id)
        upload(path,'/tmp/newbench537/'+name)
        command('sudo docker load -i '+shlex.quote('/tmp/newbench537/'+name)+' >/tmp/newbench537/'+name+'.load.log && rm -f '+shlex.quote('/tmp/newbench537/'+name),600)
    for _ in range(240):
        text=command('if [ -f /tmp/newbench537/runtime.ready ]; then echo READY; else tail -c 1200 /tmp/newbench537/setup.log; fi',30)
        if text.strip()=='READY':
            save(phase='runtime_ready',session_id=session.session_id,apps=['grocy','recipya']);return
        save(phase='installing_runtime',session_id=session.session_id,tail=text[-1200:])
        time.sleep(15)
    save(phase='runtime_setup_pending',session_id=session.session_id)

if __name__=='__main__':main()
