import asyncio
import base64
import json
import logging
import subprocess
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from harbor.models.task.verifier_mode import VerifierEnvironmentMode
from harbor.trial.single_step import SingleStepTrial
from harbor.verifier.verifier import AddTestsDirError, DownloadVerifierDirError
from pnx import remote_scoring
from pnx.agentbay_env import AgentBayEnvironment, AgentBayTransportError, ExecResult


def bare_environment():
    env = object.__new__(AgentBayEnvironment)
    env.logger = logging.getLogger('remote-scoring-test')
    env._container_name = 'test-container'
    env._shared_vm = False
    env._session = SimpleNamespace()
    env._active_branch_set = None
    env._keep_session = False
    return env


@pytest.mark.parametrize('verifier_fails', [False, True])
def test_shared_mode_scores_before_artifacts_and_always_cleans_up(tmp_path, monkeypatch, verifier_fails):
    order = []

    async def original_run(trial):
        raise AssertionError('old collect-first path used')

    async def original_verify(trial):
        order.append('score')
        if verifier_fails:
            raise RuntimeError('test infrastructure failure')
        trial.result.verifier_result = {'reward': 0}

    monkeypatch.setattr(SingleStepTrial, '_run', original_run)
    monkeypatch.setattr(SingleStepTrial, '_run_verifier', original_verify)
    monkeypatch.setattr(remote_scoring, 'resolve_task_verifier_mode', lambda _: VerifierEnvironmentMode.SHARED)
    remote_scoring.install_remote_scoring()
    installed = SingleStepTrial._run
    remote_scoring.install_remote_scoring()
    assert SingleStepTrial._run is installed

    trial = SimpleNamespace(
        agent_environment=SimpleNamespace(_score_before_artifact_collection=True),
        task=SimpleNamespace(config=None), logger=logging.getLogger('order-test'),
        paths=SimpleNamespace(result_path=tmp_path / 'result.json'),
        result=SimpleNamespace(verifier_result=None),
    )
    trial.result.model_dump_json = lambda **_: json.dumps(trial.result.verifier_result)

    async def agent():
        order.append('agent')

    async def logs():
        order.append('logs')

    async def artifacts(**kwargs):
        if not verifier_fails:
            assert json.loads(trial.paths.result_path.read_text()) == {'reward': 0}
        order.append('artifacts')

    async def stop():
        order.append('stop')

    trial._run_agent = agent
    trial._upload_agent_logs = logs
    trial._run_verifier = lambda: SingleStepTrial._run_verifier(trial)
    trial._collect_artifacts = artifacts
    trial._stop_agent_environment = stop
    if verifier_fails:
        with pytest.raises(RuntimeError, match='test infrastructure failure'):
            asyncio.run(SingleStepTrial._run(trial))
    else:
        asyncio.run(SingleStepTrial._run(trial))
    assert order == ['agent', 'logs', 'score', 'artifacts', 'stop']


@pytest.mark.parametrize('enabled,mode', [
    (False, VerifierEnvironmentMode.SHARED), (True, VerifierEnvironmentMode.SEPARATE),
])
def test_unrelated_and_separate_environment_flows_unchanged(monkeypatch, enabled, mode):
    original = AsyncMock()
    monkeypatch.setattr(SingleStepTrial, '_run', original)
    monkeypatch.setattr(SingleStepTrial, '_run_verifier', AsyncMock())
    monkeypatch.setattr(remote_scoring, 'resolve_task_verifier_mode', lambda _: mode)
    remote_scoring.install_remote_scoring()
    trial = SimpleNamespace(agent_environment=SimpleNamespace(_score_before_artifact_collection=enabled),
                            task=SimpleNamespace(config=None))
    asyncio.run(SingleStepTrial._run(trial))
    original.assert_awaited_once_with(trial)


@pytest.mark.parametrize('wrapper', [AddTestsDirError, DownloadVerifierDirError])
@pytest.mark.parametrize('transport', [True, False])
def test_only_wrapped_transport_errors_preserve_retry_class(monkeypatch, wrapper, transport):
    original_cause = AgentBayTransportError('RPC unavailable') if transport else RuntimeError('bad tests')

    async def verify(trial):
        raise wrapper('verifier setup or download failed') from original_cause

    monkeypatch.setattr(SingleStepTrial, '_run', AsyncMock())
    monkeypatch.setattr(SingleStepTrial, '_run_verifier', verify)
    remote_scoring.install_remote_scoring()
    trial = SimpleNamespace(agent_environment=SimpleNamespace(_score_before_artifact_collection=True))
    with pytest.raises(AgentBayTransportError if transport else wrapper) as caught:
        asyncio.run(SingleStepTrial._run_verifier(trial))
    if transport:
        assert caught.value is not original_cause
        assert caught.value.__cause__.__cause__ is original_cause


@pytest.mark.parametrize('container_fails', [False, True])
def test_session_deleted_even_when_container_cleanup_fails(container_fails):
    env = bare_environment()
    order = []

    async def execute(*args, **kwargs):
        order.append('container')
        if container_fails:
            raise AgentBayTransportError('response lost after docker rm')

    async def keepalive():
        order.append('keepalive')

    def delete(session):
        order.append('delete')
        return SimpleNamespace(success=True)

    env._vm_exec = execute
    env._stop_keepalive = keepalive
    env._client = SimpleNamespace(delete=delete)
    asyncio.run(env.stop(delete=True))
    assert order == ['container', 'keepalive', 'delete']
    assert env._session is None and env._container_name is None


def test_shared_vm_not_deleted_on_container_cleanup_failure():
    env = bare_environment()
    env._shared_vm = True
    session = env._session
    env._vm_exec = AsyncMock(side_effect=AgentBayTransportError('unavailable'))
    env._stop_keepalive = AsyncMock()
    env._client = SimpleNamespace(delete=lambda _: pytest.fail('shared VM deleted'))
    with pytest.raises(AgentBayTransportError):
        asyncio.run(env.stop(delete=True))
    env._stop_keepalive.assert_not_awaited()
    assert env._session is session


def test_deletion_failure_keeps_session_handle_for_cleanup_retry():
    env = bare_environment()
    session = env._session
    env._vm_exec = AsyncMock()
    env._stop_keepalive = AsyncMock()
    env._client = SimpleNamespace(delete=lambda _: SimpleNamespace(success=False))
    with pytest.raises(AgentBayTransportError, match='deletion failed'):
        asyncio.run(env.stop(delete=True))
    assert env._session is session


def test_cancelled_container_cleanup_still_releases_owned_session():
    env = bare_environment()
    env._vm_exec = AsyncMock(side_effect=asyncio.CancelledError)
    env._stop_keepalive = AsyncMock()
    deleted = []
    env._client = SimpleNamespace(delete=lambda session: (deleted.append(session), SimpleNamespace(success=True))[1])
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(env.stop(delete=True))
    env._stop_keepalive.assert_awaited_once()
    assert len(deleted) == 1
    assert env._session is None


def local_executor(env, payload_sizes):
    async def execute(command, **kwargs):
        result = subprocess.run(['bash', '-c', command], capture_output=True, text=True)
        payload_sizes.append(len(result.stdout))
        return ExecResult(return_code=result.returncode, stdout=result.stdout, stderr=result.stderr)
    env._vm_exec = execute


@pytest.mark.parametrize('size', [0, 1, 256 * 1024, 3 * 256 * 1024 + 13])
def test_file_download_is_binary_exact_and_rpc_bounded(tmp_path, size):
    data = (bytes(range(256)) * (size // 256 + 1))[:size]
    source = tmp_path / 'source with spaces'
    source.write_bytes(data)
    env = bare_environment()
    sizes = []
    local_executor(env, sizes)
    destination = tmp_path / 'download'
    asyncio.run(env._download_vm_file(str(source), destination))
    assert destination.read_bytes() == data
    assert max(sizes) <= 4 * ((256 * 1024 + 2) // 3)


def test_truncated_download_chunk_is_not_published_as_complete(tmp_path):
    env = bare_environment()
    env._vm_exec = AsyncMock(side_effect=[
        ExecResult(return_code=0, stdout='10', stderr=''),
        ExecResult(return_code=0, stdout=base64.b64encode(b'short').decode(), stderr=''),
    ])
    with pytest.raises(AgentBayTransportError, match='Incomplete'):
        asyncio.run(env._download_vm_file('/remote', tmp_path / 'download'))


def test_directory_archive_is_staged_before_bounded_transfer(tmp_path):
    env = bare_environment()
    env._artifact_mcp_max_bytes = 128 * 1024 * 1024
    env._resolve_artifact_source = AsyncMock(side_effect=lambda path: path)
    source = tmp_path / 'source'
    source.mkdir()
    content = bytes(range(256)) * 4096
    (source / 'large.bin').write_bytes(content)
    (source / 'empty').write_bytes(b'')
    commands, sizes = [], []

    async def execute(command, **kwargs):
        commands.append(command)
        command = command.replace('sudo docker exec test-container ', '')
        result = subprocess.run(['bash', '-c', command], capture_output=True, text=True)
        sizes.append(len(result.stdout))
        return ExecResult(return_code=result.returncode, stdout=result.stdout, stderr=result.stderr)

    env._vm_exec = execute
    target = tmp_path / 'extracted'
    asyncio.run(env.download_dir(str(source), target))
    assert (target / 'large.bin').read_bytes() == content
    assert (target / 'empty').read_bytes() == b''
    assert max(sizes) < 350000
    assert not any('tar -cf' in cmd and 'base64' in cmd for cmd in commands)
    assert commands[-1].startswith('rm -f -- /tmp/harbor-download-')


def test_download_temp_cleanup_failure_does_not_erase_success(tmp_path):
    env = bare_environment()
    env._vm_exec = AsyncMock(side_effect=[
        ExecResult(return_code=0, stdout='/tmp/harbor-download-test', stderr=''),
        ExecResult(return_code=0, stdout='', stderr=''),
        AgentBayTransportError('cleanup unavailable'),
    ])
    env._download_vm_file = AsyncMock()
    asyncio.run(env._download_container_output('cat /file', tmp_path / 'file'))
    env._download_vm_file.assert_awaited_once()


def test_nonzero_container_setup_is_not_reported_as_success():
    env = bare_environment()
    env._vm_exec = AsyncMock(return_value=ExecResult(return_code=1, stdout='', stderr='mkdir failed'))
    with pytest.raises(RuntimeError, match='mkdir failed'):
        asyncio.run(env._docker_exec_raw('mkdir /tests'))
