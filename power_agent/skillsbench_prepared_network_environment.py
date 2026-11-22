"""Install provider tools before restoring the original offline agent network."""
import shlex
from pnx.agentbay_env import AgentBayImagePreflightError
from power_agent.skillsbench_verifier_mapped_environment import SkillsBenchVerifierMappedArchiveEnvironment


class SkillsBenchPreparedNetworkArchiveEnvironment(SkillsBenchVerifierMappedArchiveEnvironment):
    def _container_network_mode(self):
        # Docker refuses attaching bridge to a container created in its private
        # `none` network. Start the provider preparation on bridge, then detach
        # it before startup returns and any actor can execute.
        return 'bridge' if self._network_disabled else super()._container_network_mode()

    async def _configure_container_package_mirrors(self):
        if not self._network_disabled:
            return await super()._configure_container_package_mirrors()
        name=shlex.quote(self._container_name)
        self.logger.info('[skills-prepare-network] temporary package-only bridge attached; actor has not started')
        try:
            await super()._configure_container_package_mirrors()
        finally:
            restored=await self._vm_exec('sudo docker network disconnect -f bridge '+name+' && '
                'test "$(sudo docker inspect -f '+shlex.quote('{{if .NetworkSettings.Networks.bridge}}attached{{end}}')+' '+name+')" = "" && echo SKILLS_OFFLINE_NETWORK_RESTORED',timeout_sec=30)
            if restored.return_code or 'SKILLS_OFFLINE_NETWORK_RESTORED' not in (restored.stdout or ''):
                raise AgentBayImagePreflightError('Original no-network policy was not restored after package setup')
            self.logger.info('[skills-prepare-network] original no-network policy restored before actor startup')
