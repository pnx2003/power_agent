"""Expose official SkillsBench verifier paths while Harbor uploads tests later."""
from pnx.agentbay_env import AgentBayImagePreflightError
from power_agent.skillsbench_archive_environment import SkillsBenchArchiveEnvironment


class SkillsBenchVerifierMappedArchiveEnvironment(SkillsBenchArchiveEnvironment):
    async def _after_container_started(self):
        await super()._after_container_started()
        result=await self.exec('if [ ! -e /verifier ] && [ ! -L /verifier ]; then ln -s /tests /verifier; fi; '
            'test "$(readlink /verifier)" = /tests && echo SKILLS_VERIFIER_PATH_READY',user='root',timeout_sec=30)
        if result.return_code or 'SKILLS_VERIFIER_PATH_READY' not in (result.stdout or ''):
            raise AgentBayImagePreflightError('Official SkillsBench /verifier to Harbor /tests mapping failed')
        self.logger.info('[skills-verifier] official /verifier path mapped to Harbor /tests; tests still uploaded by verifier phase')
