"""Install the prewarm entrypoint on owned VMs without stopping running trials."""
import concurrent.futures
import json
import os
from pathlib import Path
import shlex
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from power_agent.agentbay_key_pool_round395 import install
install()
from agentbay import AgentBay
from loguru import logger
logger.remove()
logger.disable('agentbay')
for key in list(os.environ):
    if key.lower() in ['http_proxy', 'https_proxy', 'all_proxy']:
        os.environ.pop(key)
RUN = ROOT / 'artifacts/skills_environment_round425_20261030'


def deploy(target):
    row = {'role': target['role'], 'task': target.get('task'), 'at': time.time()}
    try:
        keys = json.loads(Path('/cpfs01/pnx/.codex_lhy/agentbay_key_pool_round395.json').read_text())['keys']
        session = AgentBay(api_key=keys[0]).get(target['session_id']).session
        if not session:
            return dict(row, error='session_unavailable')
        script = ROOT / 'scripts/skills_environment_prewarm_round425.py'
        remote = '/tmp/skillsbench-official/prewarm425.py'
        if not session.file_system.write_file(remote, script.read_text()).success:
            return dict(row, error='prewarm_upload_failed')
        code = '''from pathlib import Path
import json,shutil
p=Path('/tmp/skillsbench-official/env/bin/bench')
backup=p.with_name('bench-original425')
if not backup.exists():shutil.copy2(p,backup)
wrapper='#!/bin/sh\\nexec /tmp/skillsbench-official/env/bin/python /tmp/skillsbench-official/prewarm425.py "$@"\\n'
temporary=p.with_name('bench-install425.tmp');temporary.write_text(wrapper);temporary.chmod(0o755);temporary.replace(p)
print(json.dumps({'installed':True,'official_cli_retained':backup.is_file(),'future_invocations_only':True}))
'''
        response = session.command.run('sudo python3 -c ' + shlex.quote(code), timeout_ms=30000)
        if not response.success:
            return dict(row, error='entrypoint_install_failed')
        row.update(json.loads(response.output))
        response = session.command.run('/tmp/skillsbench-official/env/bin/bench --help >/tmp/prewarm425-cli-check.log 2>&1; echo $?', timeout_ms=30000)
        row['cli_check_passed'] = response.success and response.output.strip() == '0'
        return row
    except Exception as error:
        return dict(row, error=type(error).__name__)


def current_targets():
    targets = {}
    folders = []
    for role in ['local', '147', '168', '189']:
        folders.extend((ROOT / 'artifacts/skills_tuning_round416_20261029' / role).glob('0[12]_*/jobs/*/retry_controller_round315.json'))
    folders.extend((ROOT / 'artifacts/glm_baselines_round403_20261027/jobs').glob('skillsbench_*/retry_controller_round315.json'))
    folders.extend((ROOT / 'artifacts/paper_baselines_round402_20261027/jobs').glob('skillsbench_*/retry_controller_round315.json'))
    folders.extend((ROOT / 'artifacts/eight_node_round428_20261030/skills_adaptation/jobs').glob('*/retry_controller_round315.json'))
    for role in ['147', '168', 'local']:
        for campaign in (ROOT / 'artifacts/post_exploration_round417_20261029' / role).glob('skills_anchor_*417'):
            folders.extend(campaign.glob('jobs/*/retry_controller_round315.json'))
    for path in folders:
        try:
            state = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        for worker in state.get('workers', {}).values():
            sid = worker.get('session_id')
            if sid and worker.get('phase') not in ['finished', 'failed']:
                targets.setdefault(sid, {'role': str(path.relative_to(ROOT)).split('/')[2], 'session_id': sid})
    return targets


if __name__ == '__main__':
    import fcntl
    with (RUN / 'deployment.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit(0)
        installed = set()
        while True:
            targets = current_targets() if '--watch' in sys.argv else {
                r['session_id']: r for r in json.loads((RUN / 'private/targets.json').read_text())}
            pending = [(sid, r) for sid, r in targets.items() if sid not in installed]
            rows = []
            with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
                for (sid, target), row in zip(pending, pool.map(deploy, [r for sid, r in pending])):
                    rows.append(row)
                    if row.get('installed') and row.get('cli_check_passed'):
                        installed.add(sid)
            with (RUN / 'deployment_events.jsonl').open('a') as stream:
                for row in rows:
                    stream.write(json.dumps(row) + '\n')
            (RUN / 'deployment_status.json').write_text(json.dumps({
                'at': time.time(), 'pid': os.getpid(), 'active_owned_workers': len(targets),
                'installed_workers': len(installed), 'last_batch': rows,
                'future_invocations_only': True}, ensure_ascii=False, indent=2))
            if '--watch' not in sys.argv:
                break
            time.sleep(120)
