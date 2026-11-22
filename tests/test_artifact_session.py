import asyncio
import shlex
import subprocess
import uuid

from harbor.environments.base import ExecResult

from power_agent.artifact_session import ArtifactTmuxSession, normalize_control_keys


def test_control_lines_are_keys_without_rewriting_script_literals():
    assert normalize_control_keys('C-c\nC-c\necho ready\n') == ['C-c', 'C-c', 'echo ready\n']
    script = "cat <<'EOF'\nC-c\nEOF\n"
    assert normalize_control_keys(script) == [script]
    assert normalize_control_keys('') == []
    assert normalize_control_keys('C-]\nquit\n') == ['C-]', 'quit\n']
    assert normalize_control_keys('C-\\\n') == ['C-\\']


def test_real_terminal_interrupts_process_and_recovers_exited_shell_without_losing_files(tmp_path):
    class LocalEnvironment:
        session_id = 'local-terminal-test'

        async def exec(self, command, **kwargs):
            result = subprocess.run(command, shell=True, capture_output=True, text=True, timeout=15)
            return ExecResult(return_code=result.returncode, stdout=result.stdout, stderr=result.stderr)

    class LocalSession(ArtifactTmuxSession):
        @property
        def _tmux_start_session(self):
            # The host login profile starts a Python banner; it is unrelated
            # to task containers and would itself receive the test's SIGINT.
            return super()._tmux_start_session.replace('bash --login', 'bash --noprofile --norc')

    name = 'artifact-test-' + uuid.uuid4().hex
    recovered = []
    session = LocalSession(
        session_name=name, environment=LocalEnvironment(), logging_path=tmp_path / 'pane.log',
        local_asciinema_recording_path=None, remote_asciinema_recording_path=None,
        cwd=str(tmp_path), on_recovery=lambda **details: recovered.append(details))

    async def exercise():
        await session.start()
        await session.send_keys(f'cd {shlex.quote(str(tmp_path))}\n', min_timeout_sec=0.1)
        await session.get_incremental_output()
        await session.send_keys('sleep 30\n', min_timeout_sec=0.1)
        await session.send_keys('C-c\nprintf kept > proof.txt\n', min_timeout_sec=0.2)
        assert (tmp_path / 'proof.txt').read_text() == 'kept'
        await session.send_keys('exit\n', min_timeout_sec=0.2)
        observation = await session.get_incremental_output()
        assert 'Files were retained' in observation
        await session.send_keys('printf resumed >> proof.txt\n', min_timeout_sec=0.2)
        assert (tmp_path / 'proof.txt').read_text() == 'keptresumed'
        assert len(recovered) == 1 and recovered[0]['commands_replayed'] == 0
        # tmux send-keys bypasses client prefix handling. A raw foreground
        # process must not swallow the Agent's request for a second host shell.
        await session.send_keys('sleep 30\n', min_timeout_sec=0.1)
        await session.send_keys('C-b', min_timeout_sec=0.1)
        await session.send_keys('c', min_timeout_sec=0.2)
        assert 'new host-shell window' in await session.get_incremental_output()
        await session.send_keys('printf window >> proof.txt\n', min_timeout_sec=0.2)
        assert (tmp_path / 'proof.txt').read_text() == 'keptresumedwindow'

    try:
        asyncio.run(exercise())
    finally:
        subprocess.run(['tmux', 'kill-session', '-t', name], capture_output=True)
