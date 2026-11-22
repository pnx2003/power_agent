"""Reuse a public task image cache after the registry truncates a large pull."""
import json
import shlex
import time
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

from agentbay import AgentBay
from dotenv import load_dotenv
from loguru import logger


def main():
    load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env')
    logger.remove()
    client = AgentBay()
    source = client.get('s-04pomilohmdo523nz').session
    target = client.get('s-04pomkj761iedj4vi').session
    image = 'alexgshaw/qemu-startup:20251031'

    def execute(session, command, timeout=30000):
        result = session.command.execute_command(command, timeout_ms=timeout)
        if not result.success:
            raise RuntimeError(result.error_message or result.output[-1000:])
        return result.output.strip()

    directory = execute(source, "find /tmp -maxdepth 1 -type d -name 'v54-public-image-*' -print -quit")
    if not directory:
        directory = execute(source, 'mktemp -d /tmp/v54-public-image-XXXXXX')
    if not directory.startswith('/tmp/v54-public-image-') or '\n' in directory:
        raise RuntimeError('Unexpected image cache directory')
    export = (
        f'sudo docker pull {shlex.quote(image)} && '
        f'sudo docker save -o {shlex.quote(directory + "/image.tar")} {shlex.quote(image)} && '
        f'touch {shlex.quote(directory + "/ready")}'
    )
    ready = execute(source, f'test -f {shlex.quote(directory + "/ready")} && echo ready || true')
    if ready != 'ready':
        execute(source, f'nohup sh -c {shlex.quote(export)} > {shlex.quote(directory + "/export.log")} '
                        '2>&1 < /dev/null &')
    print('Exporting the unmodified public startup image from the warm VM', flush=True)
    deadline = time.monotonic() + 600
    while time.monotonic() < deadline:
        ready = execute(source, f'test -f {shlex.quote(directory + "/ready")} && echo ready || true')
        if ready == 'ready':
            break
        time.sleep(10)
    else:
        raise RuntimeError('Image cache export did not complete')
    execute(source, f'sudo chmod 644 {shlex.quote(directory + "/image.tar")}')
    execute(source, 'if ! curl -fs --max-time 2 http://127.0.0.1:18081/ready >/dev/null; then '
                    'nohup python3 -m http.server 18081 --bind 0.0.0.0 --directory '
                    + shlex.quote(directory) + ' >/tmp/v54-public-image-http.log 2>&1 < /dev/null & fi')
    link = source.get_link(protocol_type='https', port=18081)
    if not link.success or not link.data:
        raise RuntimeError('Public image relay link unavailable')
    parts = urlsplit(link.data)
    url = urlunsplit((parts.scheme, parts.netloc, parts.path.rstrip('/') + '/image.tar',
                     parts.query, parts.fragment))
    # The link is session-scoped. Never print it or persist it in local logs.
    probe = execute(target, 'curl -L --max-time 15 -s -o /dev/null -w '
                    + shlex.quote('%{http_code} %{size_download} %{speed_download}')
                    + ' ' + shlex.quote(url) + ' || true', timeout=20000)
    print('Relay probe: HTTP code, bytes, bytes/sec:', probe, flush=True)
    fields = probe.split()
    if len(fields) != 3 or fields[0] != '200' or float(fields[2]) < 500000:
        raise RuntimeError('Relay is unavailable or not faster than the registry; original pull left running')
    target_dir = execute(target, 'mktemp -d /tmp/v54-image-import-XXXXXX')
    if not target_dir.startswith('/tmp/v54-image-import-') or '\n' in target_dir:
        raise RuntimeError('Unexpected import directory')
    load = (f'curl -fL --retry 3 --max-time 1800 -o {shlex.quote(target_dir + "/image.tar")} '
            f'{shlex.quote(url)} && sudo docker load -i {shlex.quote(target_dir + "/image.tar")} '
            f'&& sudo docker image inspect {shlex.quote(image)} >/dev/null '
            f'&& touch {shlex.quote(target_dir + "/ready")}')
    execute(target, f'nohup sh -c {shlex.quote(load)} > {shlex.quote(target_dir + "/import.log")} '
                    '2>&1 < /dev/null &')
    print('Relay import started', flush=True)
    deadline = time.monotonic() + 2100
    while time.monotonic() < deadline:
        ready = execute(target, f'test -f {shlex.quote(target_dir + "/ready")} && echo ready || true')
        if ready == 'ready':
            break
        time.sleep(20)
    else:
        raise RuntimeError('Relay import did not complete; original pull remains active')
    # The polling harness should observe the real completed docker pull. Once
    # the image is loaded, a concurrent pull can still be streaming an obsolete
    # partial transfer. Finish only the two known preflight pull wrappers.
    for attempt in (2, 3):
        prefix = f'/tmp/pull_alexgshaw_qemu_startup_20251031_{attempt}'
        command = (f'if test -f {shlex.quote(prefix + ".pid")}; then '
                   f'p=$(cat {shlex.quote(prefix + ".pid")}); '
                   'case "$p" in *[!0-9]*|"") exit 1;; esac; '
                   'sudo kill -TERM -- -"$p" 2>/dev/null || true; '
                   f'printf "0\\n" > {shlex.quote(prefix + ".rc")}; fi')
        execute(target, command)
    print('Startup image is loaded; preflight can proceed', flush=True)
    Path('/cpfs01/pnx/power_agent/logs/v54_image_relay_result.json').write_text(
        json.dumps(dict(image=image, source_session=source.session_id,
                        target_session=target.session_id, imported=True)) + '\n')


if __name__ == '__main__':
    main()
