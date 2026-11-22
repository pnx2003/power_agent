"""Use the existing mirror first, then Docker Hub after a failed pull attempt."""

from pnx.agentbay_env import AgentBayEnvironment


class MirrorFallbackAgentBayEnvironment(AgentBayEnvironment):
    async def _pull_image_once(self, image, attempt, timeout_sec):
        if attempt == 2 and self._registry_mirror:
            # Called before the task container starts, after the previous pull
            # process has stopped. Keep all downloaded layers in this VM.
            self.logger.warning('[v75] retry task-image pull using Docker Hub directly')
            self._registry_mirror = ''
            self._docker_installed = False
            await self._ensure_docker()
        await super()._pull_image_once(image, attempt, timeout_sec)
