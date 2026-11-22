"""Isolated refill compatibility; sampling policies and test assertions unchanged."""
import asyncio
import json
from pathlib import Path
import re
from power_agent.execution_archive_environment_round126 import ExecutionArchiveEnvironment

TASKROOT=Path('/cpfs01/pnx/terminal-bench-2-1/tasks')
INSTALL='curl -LsSf https://astral.sh/uv/0.9.5/install.sh | sh'
CACHED='test "$(/root/.local/bin/uv --version)" = "uv 0.9.5"'
BOOTSTRAP_TASKS={'pytorch-model-cli','model-extraction-relu-logits','reshard-c4-data'}


def bootstrap_script(script):
    """Resolve identical test dependencies, without running any tests."""
    prefix=script.split('pytest --ctrf',1)
    if len(prefix)!=2:raise ValueError('Unknown verifier bootstrap format')
    return prefix[0].replace(INSTALL,CACHED)+'pytest --version\n'


class RefillEnvironment(ExecutionArchiveEnvironment):
    def __init__(self,*args,infrastructure_task,**kwargs):
        self.infrastructure_task=infrastructure_task
        super().__init__(*args,**kwargs)
        install_verifier_recovery()

    def record(self,name,data):
        target=self.trial_paths.trial_dir/name
        target.write_text(json.dumps(data,indent=2)+'\n')

    async def _inspect_retry(self,call,command):
        result=await call()
        if command.startswith('tmux display-message ') and '#{pane_dead}|#{pane_current_path}' in command:
            for attempt in range(2):
                if (result.stdout or '').strip() or (result.stderr or '').strip():break
                self.logger.info('[infra289] retry blank terminal inspection, attempt=%d',attempt+1)
                await asyncio.sleep(1)
                result=await call()
        return result

    async def exec(self,command,*args,**kwargs):
        parent=super().exec
        return await self._inspect_retry(lambda:parent(command,*args,**kwargs),command)

    async def exec_in_branch(self,branch_set,branch_index,command,**kwargs):
        parent=super().exec_in_branch
        return await self._inspect_retry(lambda:parent(branch_set,branch_index,command,**kwargs),command)

    async def upload_dir(self,source_dir,target_dir,*args,**kwargs):
        result=await super().upload_dir(source_dir,target_dir,*args,**kwargs)
        if str(target_dir).rstrip('/')=='/tests' and self.infrastructure_task in BOOTSTRAP_TASKS:
            script=(TASKROOT/self.infrastructure_task/'tests/test.sh').read_text()
            if INSTALL in script:
                repaired=script.replace(INSTALL,CACHED)
                temp=self.trial_paths.trial_dir/'test-bootstrap-cached.sh';temp.write_text(repaired)
                await super().upload_file(temp,'/tests/test.sh')
                self.record('grader-bootstrap-transport.json',dict(exact_cached_uv_version='0.9.5',
                    replaced_redundant_network_installer=True,pytest_and_dependencies_unchanged=True,
                    test_assertion_files_modified=False,original_script=str(TASKROOT/self.infrastructure_task/'tests/test.sh')))
        return result

    async def prepare_verifier(self):
        if self.infrastructure_task not in BOOTSTRAP_TASKS:return
        source=TASKROOT/self.infrastructure_task/'tests/test.sh'
        script=bootstrap_script(source.read_text())
        temp=self.trial_paths.trial_dir/'grader-bootstrap.sh';temp.write_text(script)
        await super().upload_file(temp,'/tmp/infra289-grader-bootstrap.sh')
        self.record('grader-bootstrap-state.json',dict(phase='preparing_dependencies_after_agent',
            original_agent_timeout_unchanged=True,original_verifier_test_timeout_unchanged=True,
            task_assertions_not_executed=True))
        pending=asyncio.create_task(self._exec_background(
            '(bash /tmp/infra289-grader-bootstrap.sh) > /logs/verifier/bootstrap-stdout.txt 2>&1',
            cwd='/app',env={'DEBIAN_FRONTEND':'noninteractive'},user='root',deadline_sec=3600))
        while not pending.done():
            await asyncio.wait({pending},timeout=30)
            if not pending.done():
                snapshot=await self.exec('tail -c 16000 /logs/verifier/bootstrap-stdout.txt',user='root',timeout_sec=20)
                (self.trial_paths.trial_dir/'grader-bootstrap-live.txt').write_text(snapshot.stdout or '')
        result=await pending
        self.record('grader-bootstrap-state.json',dict(phase='ready' if result.return_code==0 else 'bootstrap_failed',
            returncode=result.return_code,stdout=(result.stdout or '')[-2000:],stderr=(result.stderr or '')[-1000:],
            original_agent_timeout_unchanged=True,original_verifier_test_timeout_unchanged=True))
        if result.return_code:raise RuntimeError('Verifier dependency preparation failed; original tests not started')


def install_verifier_recovery():
    from harbor.trial.single_step import SingleStepTrial
    original=SingleStepTrial._run_verifier
    if getattr(original,'_infra289',False):return
    async def verify(trial):
        env=trial.agent_environment
        if not isinstance(env,RefillEnvironment):return await original(trial)
        try:
            await env.prepare_verifier()
            return await original(trial)
        finally:
            try:
                await asyncio.wait_for(env.download_dir('/logs/verifier',trial.paths.verifier_dir),timeout=60)
            except Exception as error:
                env.record('verifier-log-recovery-error.json',dict(error=repr(error)))
    verify._infra289=True
    SingleStepTrial._run_verifier=verify


def install_unicode_rejection():
    """Return malformed Unicode as a visible tool error, without changing commands."""
    from power_agent.artifact_session import ArtifactTmuxSession
    original=ArtifactTmuxSession.send_keys
    if getattr(original,'_infra289',False):return
    async def send(self,keys,**kwargs):
        values=[keys] if isinstance(keys,str) else keys
        try:
            for value in values:value.encode('utf-8')
        except UnicodeEncodeError:
            self._recovery_notice+='UnicodeEncodeError: terminal rejected an unpaired Unicode surrogate; this action was not executed.\n'
            return None
        return await original(self,keys,**kwargs)
    send._infra289=True;ArtifactTmuxSession.send_keys=send
