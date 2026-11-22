"""Use the original image's CPython for official uvx verifier dependencies."""
from power_agent.skillsbench_verifier_mapped_environment import SkillsBenchVerifierMappedArchiveEnvironment


class SkillsBenchVerifierPythonArchiveEnvironment(SkillsBenchVerifierMappedArchiveEnvironment):
    async def exec(self, command, cwd=None, env=None, timeout_sec=None, user=None):
        if self._is_verifier_test_sh(command):
            env = dict(env or {}, UV_PYTHON='/usr/bin/python3.12')
            self.logger.info('[skills-verifier-python] official verifier uvx uses original image CPython3.12')
        return await super().exec(command, cwd=cwd, env=env, timeout_sec=timeout_sec, user=user)
