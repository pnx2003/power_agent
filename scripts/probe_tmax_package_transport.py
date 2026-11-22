"""A small paired transport measurement in one owned training container."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shlex

from agentbay import AgentBay
from dotenv import load_dotenv
from loguru import logger

PROGRAM = r'''
import json, os, signal, time, urllib.request
for key in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','all_proxy'):
    os.environ.pop(key,None)
opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
def expired(*args):raise TimeoutError('Bounded twenty-second object transfer')
signal.signal(signal.SIGALRM,expired)
rows=[];payloads={}
for i,scheme in enumerate(('http','https','https','http')):
    url=scheme+'://mirrors.aliyun.com/ubuntu/dists/jammy/InRelease'
    started=time.monotonic();signal.alarm(20)
    row=dict(index=i,scheme=scheme,url=url,proxies_unset=True)
    try:
        with opener.open(url,timeout=15) as response:
            data=response.read(2000000)
            row.update(status=response.status,bytes=len(data),declared_content_length=response.headers.get('Content-Length'))
            payloads[i]=data
    except Exception as error:row['error']=type(error).__name__+': '+str(error)
    finally:signal.alarm(0)
    row['elapsed_sec']=time.monotonic()-started;rows.append(row)
print(json.dumps(dict(rows=rows,paired_payload_byte_equal=[payloads.get(0)==payloads.get(1) if 0 in payloads and 1 in payloads else None,payloads.get(2)==payloads.get(3) if 2 in payloads and 3 in payloads else None],scope='Small InRelease object only; does not identify full package-download speed or general protocol superiority.')))
'''


def main(progress, container):
    load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env')
    for key in ('http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY', 'all_proxy'):
        os.environ.pop(key, None)
    logger.remove(); logger.disable('agentbay')
    meta = json.loads(progress.read_text())
    session = AgentBay().get(meta['vm_session']).session
    session.link_url = ''; session.token = ''
    result = session.command.run('sudo docker exec ' + shlex.quote(container) + ' python3 -c ' + shlex.quote(PROGRAM), timeout_ms=100000)
    report = dict(at=datetime.now(timezone.utc).isoformat(), vm_session=meta['vm_session'],
                  container=container, model_calls=0, hidden_test_files_read=False,
                  live_package_download_not_stopped=True, return_code=result.exit_code,
                  stderr=result.stderr, stdout=result.stdout or result.output)
    if result.exit_code == 0:
        report['measurement'] = json.loads(report['stdout'])
    output = Path('/cpfs01/pnx/power_agent/artifacts/tmax_training_package_transport_probe_20261011.json')
    output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--progress', type=Path, required=True)
    parser.add_argument('--container', required=True)
    args = parser.parse_args()
    main(args.progress, args.container)
