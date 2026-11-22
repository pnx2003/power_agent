import asyncio
import base64
import json
import logging
import shlex
import subprocess
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

from pnx.agentbay_env import AgentBayEnvironment, AgentBayTransportError, ExecResult


@pytest.mark.parametrize('message', [
    "API request failed: SSLError(SSLEOFError('unexpected EOF'))",
    "API request failed: ProxyError('Unable to connect to proxy')",
    "API request failed: HTTPSConnectionPool: Max retries exceeded",
    "API request failed: {'message': \"('Connection aborted.', ConnectionResetError(104, 'Connection reset by peer'))\"}",
    "API request failed: DEFAULT_SYS_ERROR: call tool failed",
    "API request failed: Error: ServiceUnavailable code: 503",
    "API request failed: The request has failed due to a temporary failure of the server.",
])
def test_sdk_returned_transport_errors_are_retryable(message):
    result = ExecResult(return_code=1, stdout=message, stderr='')
    assert AgentBayEnvironment._is_retryable_agentbay_control_plane_result(result)


def test_regular_shell_failure_is_not_a_transport_retry():
    result = ExecResult(return_code=1, stdout='', stderr='assertion failed')
    assert not AgentBayEnvironment._is_retryable_agentbay_control_plane_result(result)


def test_unwrapped_expired_link_error_is_retryable():
    result = ExecResult(
        return_code=127,
        stdout='',
        stderr='{"system_error":"Key has expired"}',
    )
    assert AgentBayEnvironment._is_retryable_agentbay_control_plane_result(result)


def test_long_quoted_script_uses_upload_and_preserves_literal_content(tmp_path):
    environment = object.__new__(AgentBayEnvironment)
    environment._shared_vm = False
    environment._durable_exec = True
    environment.logger = logging.getLogger('long-script-test')
    uploaded, rpc_commands = [], []
    literal = "quotes '\" and literal $(false), backticks `false` 中文\n" * 4000
    command = 'printf %s ' + shlex.quote(literal)

    async def upload(source, destination):
        shutil.copyfile(source, destination)
        uploaded.append(Path(destination))

    def run(command, **kwargs):
        rpc_commands.append(command)
        result = subprocess.run(command, shell=True, capture_output=True, text=True, check=True)
        return SimpleNamespace(exit_code=0, stdout=result.stdout, stderr='')

    environment._upload_to_vm = upload
    environment._session = SimpleNamespace(command=SimpleNamespace(run=run))
    builder = environment._durable_exec_command
    environment._durable_exec_command = lambda cmd, directory, timeout: builder(cmd, str(tmp_path / 'invoke'), timeout)
    try:
        result = asyncio.run(environment._vm_exec(command, timeout_sec=10))
        assert result.stdout == literal and result.return_code == 0
        assert len(uploaded) == 1 and uploaded[0].read_text() == command
        assert max(len(item.encode()) for item in rpc_commands) < 8192
    finally:
        for path in uploaded:
            path.unlink()


def test_container_long_command_is_staged_outside_docker_argv():
    environment = object.__new__(AgentBayEnvironment)
    commands = []
    literal = 'echo command\n' * 20000

    async def upload(command):
        assert command == literal
        return '/tmp/harbor-command-test.sh'

    async def execute(command, **kwargs):
        commands.append(shlex.split(command))
        return ExecResult(return_code=0, stdout='done', stderr='')

    environment._stage_vm_script = upload
    environment._vm_exec = execute
    asyncio.run(environment._exec_container_command(
        ['sudo', 'docker', 'exec', '-u', '1000', 'branch'], literal, 30))
    assert commands[-1] == ['sudo', 'docker', 'exec', '-u', '1000', 'branch', 'bash',
                            '/tmp/harbor-command-test.sh']
    assert all(len(shlex.join(command)) < 1024 for command in commands)


def test_durable_envelope_returns_original_exit_and_does_not_repeat_command(tmp_path):
    counter = tmp_path / 'counter'
    command = f"echo once >> {shlex.quote(str(counter))}; printf 'output\\n'; printf 'error\\n' >&2; exit 7"
    wrapped = AgentBayEnvironment._durable_exec_command(command, str(tmp_path / 'invocation'), 5)
    for _ in range(2):
        result = subprocess.run(wrapped, shell=True, capture_output=True, text=True, check=True)
        data = json.loads(result.stdout)
        assert data['return_code'] == 7
        assert base64.b64decode(data['stdout']) == b'output\n'
        assert base64.b64decode(data['stderr']) == b'error\n'
    assert counter.read_text() == 'once\n'


def test_concurrent_duplicate_requests_wait_for_one_worker(tmp_path):
    counter = tmp_path / 'counter'
    command = f"sleep 0.2; echo once >> {shlex.quote(str(counter))}; printf done"
    wrapped = AgentBayEnvironment._durable_exec_command(command, str(tmp_path / 'invocation'), 5)
    with subprocess.Popen(wrapped, shell=True, stdout=subprocess.PIPE, text=True) as first:
        second = subprocess.run(wrapped, shell=True, capture_output=True, text=True, check=True)
        output, _ = first.communicate(timeout=10)
    assert json.loads(output) == json.loads(second.stdout)
    assert counter.read_text() == 'once\n'


@pytest.mark.parametrize('response_lost_after_execution', [False, True])
@pytest.mark.parametrize('returned_error', ['API request failed: ProxyError',
                                         'API request failed: ConnectionResetError(104, "Connection reset by peer")'])
def test_transport_retry_reuses_same_remote_invocation(tmp_path, monkeypatch, response_lost_after_execution, returned_error):
    environment = object.__new__(AgentBayEnvironment)
    environment._shared_vm = False
    environment._durable_exec = True
    environment.logger = logging.getLogger('durable-test')
    commands = []
    counter = tmp_path / 'counter'

    def run(command, **kwargs):
        if command.startswith('rm -rf -- '):
            return SimpleNamespace(exit_code=0, stdout='', stderr='')
        commands.append(command)
        if len(commands) == 1 and not response_lost_after_execution:
            return SimpleNamespace(exit_code=1, stdout=returned_error, stderr='')
        result = subprocess.run(command, shell=True, capture_output=True, text=True, check=True)
        if len(commands) == 1:
            return SimpleNamespace(exit_code=1, stdout=returned_error, stderr='')
        return SimpleNamespace(exit_code=result.returncode, stdout=result.stdout, stderr=result.stderr)

    async def no_sleep(*args):
        pass

    build = AgentBayEnvironment._durable_exec_command
    environment._durable_exec_command = lambda command, directory, timeout: build(
        command, str(tmp_path / 'invocation'), timeout)
    environment._session = SimpleNamespace(command=SimpleNamespace(run=run))
    monkeypatch.setattr('pnx.agentbay_env.asyncio.sleep', no_sleep)
    result = asyncio.run(environment._vm_exec(f'echo once >> {shlex.quote(str(counter))}', timeout_sec=5))
    assert result.return_code == 0
    assert len(commands) == 2 and commands[0] == commands[1]
    assert counter.read_text() == 'once\n'


def test_exhausted_transport_retries_raise_typed_error(monkeypatch):
    environment = object.__new__(AgentBayEnvironment)
    environment._shared_vm = False
    environment._durable_exec = True
    environment.logger = logging.getLogger('durable-test')
    calls = []

    def run(command, **kwargs):
        if command.startswith('rm -rf -- '):
            return SimpleNamespace(exit_code=0, stdout='', stderr='')
        calls.append(command)
        return SimpleNamespace(exit_code=1, stdout='API request failed: ProxyError', stderr='')

    async def no_sleep(*args):
        pass

    environment._session = SimpleNamespace(command=SimpleNamespace(run=run))
    monkeypatch.setattr('pnx.agentbay_env.asyncio.sleep', no_sleep)
    with pytest.raises(AgentBayTransportError):
        asyncio.run(environment._vm_exec('true'))
    assert len(calls) == 6


def test_expired_link_url_falls_back_to_api_mcp(monkeypatch):
    environment = object.__new__(AgentBayEnvironment)
    environment._shared_vm = False
    environment._durable_exec = False
    environment._api_mcp_fallback = False
    environment.logger = logging.getLogger('expired-link-test')
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        if len(calls) == 1:
            return SimpleNamespace(
                exit_code=127,
                stdout='API request failed: Key has expired',
                stderr='',
            )
        return SimpleNamespace(exit_code=0, stdout='ok', stderr='')

    async def no_sleep(*args):
        pass

    session = SimpleNamespace(
        link_url='expired-link',
        token='expired-token',
        command=SimpleNamespace(run=run),
    )
    environment._session = session
    monkeypatch.setattr('pnx.agentbay_env.asyncio.sleep', no_sleep)
    result = asyncio.run(environment._vm_exec('true'))
    assert result.return_code == 0 and result.stdout == 'ok'
    assert len(calls) == 2
    assert session.link_url == '' and session.token == ''
    assert environment._api_mcp_fallback is True


def test_pending_execution_polls_do_not_exhaust_transport_retry_limit(monkeypatch):
    environment = object.__new__(AgentBayEnvironment)
    environment._shared_vm = False
    environment._durable_exec = True
    environment.logger = logging.getLogger('pending-test')
    calls = []

    def run(command, **kwargs):
        if command.startswith('rm -rf -- '):
            return SimpleNamespace(exit_code=0, stdout='', stderr='')
        calls.append(command)
        payload = ({'pending': True} if len(calls) <= 8 else
                   {'stdout': base64.b64encode(b'done').decode(), 'stderr': '', 'return_code': 0})
        return SimpleNamespace(exit_code=0, stdout=json.dumps(payload), stderr='')

    async def no_sleep(*args):
        pass

    monkeypatch.setattr('pnx.agentbay_env.asyncio.sleep', no_sleep)
    environment._session = SimpleNamespace(command=SimpleNamespace(run=run))
    result = asyncio.run(environment._vm_exec('long-command', timeout_sec=30))
    assert result.stdout == 'done' and len(calls) == 9
    assert len(set(calls)) == 1


def test_real_long_command_survives_pending_poll_without_reexecution(tmp_path):
    environment = object.__new__(AgentBayEnvironment)
    environment._shared_vm = False
    environment._durable_exec = True
    environment.logger = logging.getLogger('pending-real-test')
    calls, payloads = [], []
    counter = tmp_path / 'counter'
    build = AgentBayEnvironment._durable_exec_command
    environment._durable_exec_command = lambda cmd, directory, timeout: build(cmd, str(tmp_path / 'invocation'), timeout)

    def run(command, **kwargs):
        if command.startswith('rm -rf -- '):
            return SimpleNamespace(exit_code=0, stdout='', stderr='')
        calls.append(command)
        result = subprocess.run(command, shell=True, capture_output=True, text=True, check=True)
        payloads.append(json.loads(result.stdout))
        return SimpleNamespace(exit_code=0, stdout=result.stdout, stderr='')

    environment._session = SimpleNamespace(command=SimpleNamespace(run=run))
    result = asyncio.run(environment._vm_exec(
        f'sleep 6; echo once >> {shlex.quote(str(counter))}; printf done; exit 7', timeout_sec=15))
    assert result.return_code == 7 and result.stdout == 'done'
    assert payloads[0] == {'pending': True}
    assert len(calls) == 2 and calls[0] == calls[1]
    assert counter.read_text() == 'once\n'


def test_legacy_transport_does_not_blindly_reexecute_new_ssl_failures():
    environment = object.__new__(AgentBayEnvironment)
    environment._shared_vm = False
    environment._durable_exec = False
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(exit_code=1, stdout='API request failed: SSLError', stderr='')

    environment._session = SimpleNamespace(command=SimpleNamespace(run=run))
    with pytest.raises(AgentBayTransportError, match='durable_exec is required'):
        asyncio.run(environment._vm_exec('send-action'))
    assert calls == ['send-action']


@pytest.mark.parametrize('enabled,release,expected', [
    (False, 'bullseye', False), (True, 'bullseye', True), (True, 'bookworm', False),
])
def test_eol_index_option_only_affects_opted_in_bullseye(tmp_path, enabled, release, expected):
    environment = object.__new__(AgentBayEnvironment)
    environment._container_name = 'test'
    environment._allow_eol_bullseye = enabled
    environment.logger = logging.getLogger('eol-test')
    commands = []

    async def execute(command, **kwargs):
        commands.append(command)
        return ExecResult(return_code=0, stdout='MIRROR_CONFIG_DONE PACKAGE_SETUP_READY', stderr='')

    async def noop(*args):
        pass

    environment._vm_exec = execute
    async def package_setup(*args, **kwargs):
        return ExecResult(return_code=0, stdout='PACKAGE_SETUP_READY', stderr='')

    environment._exec_background = package_setup
    environment._inject_uv_binary = noop
    environment._require_container_running = noop
    asyncio.run(environment._configure_container_package_mirrors())
    if not enabled:
        assert 'Check-Valid-Until' not in commands[0]
        return
    etc = tmp_path / 'etc'
    apt = etc / 'apt/apt.conf.d'
    apt.mkdir(parents=True)
    (etc / 'os-release').write_text(f'ID=debian\nVERSION_CODENAME={release}\n')
    sources = etc / 'apt/sources.list'
    original = ('deb http://deb.debian.org/debian bullseye main\n'
                'deb http://security.debian.org/debian-security bullseye-security main\n')
    sources.write_text(original)
    source_dir = etc / 'apt/sources.list.d'
    source_dir.mkdir()
    deb822 = source_dir / 'debian.sources'
    deb822.write_text('Types: deb\nURIs: http://mirrors.aliyun.com/debian-security\nSuites: bullseye-security\n')
    setup = environment._bullseye_snapshot_setup_command()
    setup = setup.replace('/etc/', str(etc) + '/')
    subprocess.run(['sh', '-c', setup], check=True, capture_output=True)
    setting = apt / '99harbor-bullseye-eol'
    assert setting.exists() == expected
    if expected:
        assert setting.read_text() == 'Acquire::Check-Valid-Until "false";\n'
        assert 'AllowUnauthenticated' not in setting.read_text()
        assert 'deb http://deb.debian.org/debian bullseye main' in sources.read_text()
        assert 'snapshot.debian.org/archive/debian-security/20260901T000000Z/' in sources.read_text()
        assert 'snapshot.debian.org/archive/debian-security/20260901T000000Z/' in deb822.read_text()
    else:
        assert sources.read_text() == original
