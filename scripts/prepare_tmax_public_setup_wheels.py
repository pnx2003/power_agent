"""Download original public setup requirements for the native Python target."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

from agentbay import AgentBay
from dotenv import load_dotenv
from loguru import logger
from packaging.utils import parse_wheel_filename

ROOT = Path('/cpfs01/pnx/power_agent')
PROXY_NAMES = ('http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY', 'all_proxy')
TARGET_PROGRAM = '''import json,sys,platform,subprocess
result=subprocess.run([sys.executable,'-m','pip','debug','--verbose'],capture_output=True,text=True)
print(json.dumps(dict(python_version=list(sys.version_info[:3]),implementation=sys.implementation.name,machine=platform.machine(),libc=platform.libc_ver(),pip_debug_return_code=result.returncode,pip_debug_stdout=result.stdout,pip_debug_stderr=result.stderr)))'''


def utc():
    return datetime.now(timezone.utc).isoformat()


def main(progress, container, saved_target=None, proxy_fallback=False):
    load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env')
    for key in PROXY_NAMES:
        os.environ.pop(key, None)
    logger.remove(); logger.disable('agentbay')
    meta = json.loads(progress.read_text())
    environment = Path(meta['environment_source'])
    name = environment.parent.name
    requirements = []
    for line in (environment / 'post_install.sh').read_text().splitlines():
        arguments = shlex.split(line.strip())
        if arguments[:2] == ['pip3', 'install']:
            requirements.extend(arguments[2:])
    if any(spec.startswith('-') for spec in requirements):
        raise ValueError('This preparation helper requires the declared plain original public specs')
    directory = ROOT / 'artifacts/tmax_public_setup_wheel_cache_20261011' / (name + ('_local_proxy_fallback' if proxy_fallback else ''))
    directory.mkdir(parents=True, exist_ok=True)
    output = directory / 'manifest.json'
    report = dict(phase='reading_native_python_target', started_at=utc(), pid=os.getpid(),
                  original_public_script=str(environment / 'post_install.sh'),
                  requirements=requirements, model_calls=0, hidden_tests_read=False,
                  proxies_unset_before_attempt=True, proxy_fallback=proxy_fallback,
                  transport='Bounded localhost proxy fallback after documented original native PyPI ReadTimeout' if proxy_fallback else 'Direct public PyPI with all proxy env unset')
    def save():
        output.write_text(json.dumps(report, indent=2) + '\n')
    save()
    if saved_target:
        previous = json.loads(saved_target.read_text())
        debug = (saved_target.parent / 'native_pip_debug.txt').read_text()
        native = dict(previous['native_python'], pip_debug_stdout=debug, pip_debug_stderr='')
        report['native_target_observed_source'] = str(saved_target)
    else:
        session = AgentBay().get(meta['vm_session']).session
        session.link_url = ''; session.token = ''
        result = session.command.run('sudo docker exec ' + shlex.quote(container) + ' python3 -c ' + shlex.quote(TARGET_PROGRAM), timeout_ms=30000)
        if result.exit_code:
            raise RuntimeError('Could not read actual native Python/pip target')
        native = json.loads(result.stdout or result.output)
    (directory / 'native_pip_debug.txt').write_text(native['pip_debug_stdout'] + native['pip_debug_stderr'])
    lines = native['pip_debug_stdout'].splitlines()
    marker = next(i for i, line in enumerate(lines) if line.startswith('Compatible tags:'))
    tags = [line.strip() for line in lines[marker + 1:] if len(line.strip().split('-')) == 3]
    platforms = list(dict.fromkeys(tag.rsplit('-', 1)[1] for tag in tags if tag.rsplit('-', 1)[1] != 'any'))
    report.update(native_python={k: v for k, v in native.items() if not k.startswith('pip_debug_')},
                  native_compatible_tag_count=len(tags), target_platforms=platforms,
                  target_abis=['cp' + str(native['python_version'][0]) + str(native['python_version'][1]), 'abi3', 'none'])
    report['host_resolver'] = subprocess.check_output([sys.executable, '-m', 'pip', '--version'], text=True).strip()
    major, minor = native['python_version'][:2]
    command = [sys.executable, '-m', 'pip', 'download', '--dest', str(directory),
               '--index-url', 'https://pypi.org/simple', '--only-binary=:all:',
               '--python-version', f'{major}.{minor}', '--implementation', 'cp',
               '--timeout', '60', '--retries', '2']
    for abi in report['target_abis']:
        command.extend(['--abi', abi])
    for platform_name in platforms:
        command.extend(['--platform', platform_name])
    command.extend(requirements)
    report.update(phase='downloading_native_target_wheels', download_command=command,
                  resolver_scope='Host pip resolves the original unpinned specs for the observed native target; not claimed identical to a failed old online resolver')
    save()
    download_environment = os.environ.copy()
    if proxy_fallback:
        download_environment.update(http_proxy='http://127.0.0.1:7897', https_proxy='http://127.0.0.1:7897')
        report['maximum_download_sec'] = 900
        save()
    with (directory / 'pip_download.stdout').open('w') as stdout, (directory / 'pip_download.stderr').open('w') as stderr:
        try:
            finished = subprocess.run(command, stdout=stdout, stderr=stderr, env=download_environment,
                                      timeout=900 if proxy_fallback else None)
            return_code = finished.returncode
        except subprocess.TimeoutExpired:
            return_code = 124
            report['download_error'] = 'Bounded localhost transport attempt exceeded 900 seconds'
    report['download_return_code'] = return_code
    wheel_rows = []
    supported = set(tags)
    for path in sorted(directory.glob('*.whl')):
        package, version, build, wheel_tags = parse_wheel_filename(path.name)
        matching = sorted(str(tag) for tag in wheel_tags if str(tag) in supported)
        wheel_rows.append(dict(file=str(path), bytes=path.stat().st_size, package=str(package),
                               version=str(version), native_compatible_tags=matching))
    report.update(wheels=wheel_rows, total_bytes=sum(row['bytes'] for row in wheel_rows),
                  all_wheels_native_tag_compatible=all(row['native_compatible_tags'] for row in wheel_rows),
                  phase='ready_for_native_install' if return_code == 0 and wheel_rows and all(row['native_compatible_tags'] for row in wheel_rows) else 'download_or_target_error',
                  ended_at=utc(), native_install_not_yet_validated=True)
    save()
    print(json.dumps(dict(phase=report['phase'], requirement_count=len(requirements),
                         wheel_count=len(wheel_rows), total_bytes=report['total_bytes'], manifest=str(output))), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--progress', type=Path, required=True)
    parser.add_argument('--container', required=True)
    parser.add_argument('--saved-native-target', type=Path)
    parser.add_argument('--local-proxy-fallback', action='store_true')
    args = parser.parse_args()
    main(args.progress, args.container, args.saved_native_target, args.local_proxy_fallback)
