"""Retry failed pre-evaluation runtime installs using alternate package indexes."""
from concurrent.futures import ThreadPoolExecutor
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
from loguru import logger
logger.remove(); logger.disable('agentbay')
from power_agent.agentbay_key_pool_round395 import install
install()
from agentbay import AgentBay

RUN = ROOT / 'artifacts/skills_transfer_round431_20261030'
IMAGES = ROOT / 'artifacts/skills_image_switch_round430_20261030/sessions.json'

SCRIPT = '''#!/bin/bash
set -eu
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
cd /tmp/skillsbench-official
export UV_HTTP_TIMEOUT=30 UV_HTTP_RETRIES=2
./uv pip install --python env/bin/python --index-url https://pypi.org/simple benchflow==0.6.3 || \
./uv pip install --python env/bin/python --index-url https://mirrors.aliyun.com/pypi/simple/ benchflow==0.6.3
touch /tmp/skillsbench-official/ready
echo SETUP431_READY
'''


def main():
    keys = json.loads(Path('/cpfs01/pnx/.codex_lhy/agentbay_key_pool_round395.json').read_text())['keys']
    sessions = json.loads(IMAGES.read_text())
    def repair(session_id):
        row = dict(session_id=session_id, at=time.time())
        try:
            session = AgentBay(api_key=keys[0]).get(session_id).session
            if not session:
                return dict(row, phase='session_unavailable')
            check = session.command.run("if test -f /tmp/skillsbench-official/ready; then echo READY; "
                "elif pgrep -f '^bash /tmp/skillsbench-official-setup.sh$|^bash /tmp/skillsbench-install431.sh$' >/dev/null; then echo INSTALLING; "
                "elif test -x /tmp/skillsbench-official/env/bin/python; then echo RETRY; else echo TRANSFERRING; fi", timeout_ms=15000)
            if not check.success:
                return dict(row, phase='check_failed')
            state = check.stdout.strip()
            if state != 'RETRY':
                return dict(row, phase=state)
            written = session.file_system.write_file('/tmp/skillsbench-install431.sh', SCRIPT)
            if not written.success:
                return dict(row, phase='script_upload_failed')
            launched = session.command.run('nohup bash /tmp/skillsbench-install431.sh '
                '>/tmp/skillsbench-install431.log 2>&1 </dev/null & echo $!', timeout_ms=15000)
            return dict(row, phase='alternate_index_started' if launched.success else 'start_failed',
                        pid=launched.stdout.strip() if launched.success else None)
        except Exception as error:
            return dict(row, phase='error', error=type(error).__name__)
    with ThreadPoolExecutor(max_workers=6) as pool:
        rows = list(pool.map(repair, sessions))
    RUN.mkdir(parents=True, exist_ok=True)
    (RUN / 'setup_repair.json').write_text(json.dumps(dict(at=time.time(), rows=rows), indent=2))
    from collections import Counter
    print(json.dumps(dict(at=time.time(), phases=dict(Counter(r['phase'] for r in rows)))))


if __name__ == '__main__':
    main()
