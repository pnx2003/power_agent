"""Read-only VM/container networking probe for the running v63 count tasks."""
import concurrent.futures
import json
import os
from pathlib import Path
import re
import shlex

from agentbay import AgentBay
from dotenv import load_dotenv
from loguru import logger


def inspect(arm):
    trial = next(Path(f'jobs/exact-token-v63-{arm}-remote147-pilot-20260926').glob('count-dataset-tokens__*/trial.log'))
    session_id = re.search(r'\[agentbay\] session=(\S+)', trial.read_text()).group(1)
    session = AgentBay().get(session_id).session
    session.link_url = ''
    session.token = ''
    def run(command):
        result = session.command.execute_command(command, timeout_ms=60000)
        return result.output
    containers = run("sudo docker ps -aq").split()
    info = json.loads(run('sudo docker inspect ' + ' '.join(shlex.quote(c) for c in containers)))
    summary = [{'name': c['Name'], 'image': c['Config']['Image'],
                'paused': c['State']['Paused'], 'running': c['State']['Running'],
                'network': c['HostConfig']['NetworkMode'],
                'attachments': list(c['NetworkSettings']['Networks']),
                'dns': c['HostConfig'].get('Dns'), 'extra_hosts': c['HostConfig'].get('ExtraHosts')}
               for c in info]
    probes = {}
    for host in ('huggingface.co', 'hf-mirror.com', 'pypi.org'):
        command = f'curl -4 -sS -L -o /dev/null -w "http=%{{http_code}} ip=%{{remote_ip}}\\n" --connect-timeout 4 --max-time 8 https://{host}/'
        probes['vm:' + host] = run(command)
        # MH may swap the live branch between endpoint checks.
        live_ids = run('sudo docker ps -q').split()
        info = json.loads(run('sudo docker inspect ' + ' '.join(shlex.quote(c) for c in live_ids)))
        active = [c for c in info if c['State']['Running'] and not c['State']['Paused']]
        if active:
            probes['container:' + host] = run('sudo docker exec ' + shlex.quote(active[0]['Name']) + ' sh -c ' + shlex.quote(command))
    return {'arm': arm, 'containers': summary, 'probes': probes}


if __name__ == '__main__':
    logger.remove()
    load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env')
    for name in ('http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'all_proxy', 'ALL_PROXY'):
        os.environ.pop(name, None)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        for result in pool.map(inspect, ('uniform', 'mixture')):
            print(json.dumps(result), flush=True)
