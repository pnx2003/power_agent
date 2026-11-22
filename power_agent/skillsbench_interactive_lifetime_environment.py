"""Keep two original short-lived Skills images available to Harbor's tmux actor."""
from power_agent.skillsbench_verifier_mapped_environment import SkillsBenchVerifierMappedArchiveEnvironment


class SkillsBenchInteractiveLifetimeArchiveEnvironment(SkillsBenchVerifierMappedArchiveEnvironment):
    async def _inject_uv_binary(self):
        if self.task_env_config.docker_image != 'ghcr.io/pnx2003/skillsbench:setup-fuzzing-py-v1.1':
            return await super()._inject_uv_binary()
        # This original task already pins uv/uvx 0.9.22. The generic provider
        # injection would overwrite these with TerminalBench's 0.9.5 cache.
        from pnx.agentbay_env import AgentBayImagePreflightError
        checked = await self.exec('/root/.local/bin/uv --version && /root/.local/bin/uvx --version', timeout_sec=30)
        if checked.return_code or 'uv 0.9.22' not in (checked.stdout or ''):
            raise AgentBayImagePreflightError('Original setup-fuzzing-py uv 0.9.22 missing')
        await self._inject_cpython()

    def _container_process_override(self):
        if self.task_env_config.docker_image in (
            'ghcr.io/pnx2003/skillsbench:parallel-tfidf-search-v1.1',
            'ghcr.io/pnx2003/skillsbench:setup-fuzzing-py-v1.1',
        ):
            # Both original published images have no ENTRYPOINT. Preserve
            # their image/rootfs/config while supplying Harbor's interactive
            # command to the existing detached, open-stdin, tty docker run.
            return '', ' /bin/bash'
        return super()._container_process_override()
