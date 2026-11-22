from pathlib import Path
from types import SimpleNamespace
import logging
import pytest
from scripts.infra_support_round289 import bootstrap_script,RefillEnvironment,install_unicode_rejection
from power_agent.execution_archive_environment_round126 import ExecutionArchiveEnvironment


def test_dependency_pins_and_no_test_execution():
    root=Path('/cpfs01/pnx/terminal-bench-2-1/tasks')
    for task in ['pytorch-model-cli','model-extraction-relu-logits','reshard-c4-data']:
        script=(root/task/'tests/test.sh').read_text();warm=bootstrap_script(script)
        assert '/tests/test_outputs.py' not in warm and '--ctrf' not in warm
        assert warm.endswith('pytest --version\n')
        for line in script.splitlines():
            if '-w ' in line:assert line in warm
    assert 'uv 0.9.5' in bootstrap_script((root/'pytorch-model-cli/tests/test.sh').read_text())


@pytest.mark.asyncio
async def test_retry_only_empty_failed_readonly_inspection(monkeypatch):
    replies=[SimpleNamespace(return_code=1,stdout='',stderr=''),SimpleNamespace(return_code=0,stdout='0|/app',stderr='')];seen=[]
    async def execute(self,command,*args,**kwargs):seen.append(command);return replies.pop(0)
    monkeypatch.setattr(ExecutionArchiveEnvironment,'exec',execute)
    env=object.__new__(RefillEnvironment);env.logger=logging.getLogger('test')
    command="tmux display-message -p -t session '#{pane_dead}|#{pane_current_path}'"
    assert (await env.exec(command)).stdout=='0|/app'
    assert seen==[command,command]


@pytest.mark.asyncio
async def test_invalid_unicode_rejected_without_editing_valid_commands(monkeypatch):
    from power_agent.artifact_session import ArtifactTmuxSession
    executed=[]
    async def send(self,keys,**kwargs):executed.append(keys)
    monkeypatch.setattr(ArtifactTmuxSession,'send_keys',send)
    install_unicode_rejection();session=SimpleNamespace(_recovery_notice='')
    await ArtifactTmuxSession.send_keys(session,['echo hello\n'])
    await ArtifactTmuxSession.send_keys(session,['echo \ud83d\n'])
    assert executed==[['echo hello\n']]
    assert 'UnicodeEncodeError:' in session._recovery_notice and 'not executed' in session._recovery_notice


@pytest.mark.asyncio
async def test_blank_success_in_branch_inspection_is_retried(monkeypatch):
    replies=[SimpleNamespace(return_code=0,stdout='',stderr=''),SimpleNamespace(return_code=0,stdout='0|/app',stderr='')];seen=[]
    async def execute(self,branch_set,index,command,**kwargs):seen.append((branch_set,index,command));return replies.pop(0)
    monkeypatch.setattr(ExecutionArchiveEnvironment,'exec_in_branch',execute)
    env=object.__new__(RefillEnvironment);env.logger=logging.getLogger('test')
    command="tmux display-message -p -t session '#{pane_dead}|#{pane_current_path}'"
    assert (await env.exec_in_branch('saved-branch',0,command)).stdout=='0|/app'
    assert seen==[('saved-branch',0,command)]*2
