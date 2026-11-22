"""Read-only progress observations of the three disposable TMax build VMs."""
import asyncio
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path

from agentbay import AgentBay
from dotenv import load_dotenv
from loguru import logger

ROOT = Path('/cpfs01/pnx/power_agent')
COMMAND = '''for d in /tmp/harbor-exec-*; do
  if test -f "$d/command.sh" && grep -q "sudo docker build" "$d/command.sh"; then
    printf 'BUILD_RESULT='; test -f "$d/exit" && cat "$d/exit" || echo pending
    printf 'ORIGINAL_BASE_CACHE_STEP\n'
    grep -A 2 'RUN bash /tmp/base_install.sh && rm /tmp/base_install.sh' "$d/stdout" | head -n 3 || true
    tail -n 10 "$d/stdout"
    printf 'ORIGINAL_BUILD_PACKAGE_ERRORS\\n'
    grep -E '(^E:|command not found|ModuleNotFoundError|No matching distribution found|ERROR:)' "$d/stdout" | tail -n 12 || true
    tail -n 3 "$d/stderr"
  fi
done
printf 'LIVE_PUBLIC_WHEEL_DOWNLOAD_BYTES\\n'
for c in $(sudo docker ps -q); do
  printf 'NATIVE_DOWNLOAD_PROXY_VALUE_PRESENCE %s\\n' "$c"
  sudo docker exec "$c" sh -c 'for p in http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY; do eval "v=\\${$p:-}"; printf "%s=" "$p"; if test -n "$v"; then echo present; else echo absent_or_empty; fi; done' || true
  sudo docker exec "$c" sh -c 'find /tmp -type f -name "*.whl" -printf "%f %s bytes\\n" 2>/dev/null' || true
done'''


def observe(progress):
    row = json.loads(progress.read_text())
    row['progress_artifact'] = str(progress)
    name = Path(row['environment_source']).parent.name
    suffix = progress.parent.name.removeprefix('tmax_env_probe_' + name)
    exact_owner = ROOT / 'artifacts' / ('tmax_training_environment_probe' + suffix + '.json')
    if exact_owner.exists() and json.loads(exact_owner.read_text()).get('tasks', {}).get(name, {}).get('cleanup_complete'):
        row['observation_skipped'] = 'Actual owning probe already cleaned up this VM'
        return row
    # A cold build progress record persists after its owner deletes the VM.
    # Never query a session whose corresponding original probe cleaned up.
    for manifest_path in (ROOT / 'artifacts').glob('tmax_training_environment_probe*_20261011.json'):
        manifest = json.loads(manifest_path.read_text())
        task = manifest.get('tasks', {}).get(name, {})
        if task.get('cleanup_complete') and (task.get('vm_session') == row['vm_session'] or task.get('build', {}).get('native_cache_export', {}).get('vm_session') == row['vm_session']):
            row['observation_skipped'] = 'Owned original probe already cleaned up this VM'
            return row
    try:
        session = AgentBay().get(row['vm_session']).session
        session.link_url = ''
        session.token = ''
        result = session.command.run(COMMAND, timeout_ms=30000)
        row.update(observation_return_code=result.exit_code,
                   stdout=result.stdout or result.output, stderr=result.stderr)
    except Exception as error:
        row['observation_error'] = f'{type(error).__name__}: {error}'
    return row


async def main(selected=None, run_label=''):
    load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env')
    for key in ('http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY', 'all_proxy'):
        os.environ.pop(key, None)
    logger.remove(); logger.disable('agentbay')
    progress = selected or sorted((ROOT / 'artifacts').glob('tmax_env_probe_*_build_compat_retry_20261011/native_build_progress.json'))
    rows = await asyncio.gather(*(asyncio.to_thread(observe, path) for path in progress))
    artifact = {'at': datetime.now(timezone.utc).isoformat(), 'read_only': True,
                'model_calls': 0, 'hidden_test_files_read': False, 'rows': rows}
    output = ROOT / 'artifacts' / ('tmax_training_environment_native_progress' + ('_' + run_label if run_label else '') + '_20261011.json')
    output.write_text(json.dumps(artifact, indent=2) + '\n')
    print(json.dumps(artifact, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--progress', type=Path, action='append')
    parser.add_argument('--run-label', default='')
    args = parser.parse_args()
    asyncio.run(main(args.progress, args.run_label))
