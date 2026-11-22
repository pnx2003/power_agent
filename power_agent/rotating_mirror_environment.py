"""Retry task images on alternate configured mirrors while retaining VM layers."""

from pnx.agentbay_env import AgentBayEnvironment


class RotatingMirrorAgentBayEnvironment(AgentBayEnvironment):
    async def _pull_image_once(self, image, attempt, timeout_sec):
        if not hasattr(self, '_pull_mirror_choices'):
            configured = self._registry_mirror
            self._pull_mirror_choices = ([configured] if isinstance(configured, str)
                                         else list(configured))
        choices = self._pull_mirror_choices
        if choices:
            selected = choices[(attempt-1) % len(choices)]
            if self._registry_mirror != selected:
                self._registry_mirror = selected
                self._docker_installed = False
                self.logger.info('[v81] retry image pull using configured mirror %s; retaining VM layers', selected)
                await self._ensure_docker()
        await super()._pull_image_once(image, attempt, timeout_sec)


class RefillAgentBayEnvironment(RotatingMirrorAgentBayEnvironment):
    async def exec(self, command, cwd=None, env=None, timeout_sec=None, user=None):
        result = await super().exec(command, cwd=cwd, env=env,
                                    timeout_sec=timeout_sec, user=user)
        error = (result.stderr or '') + (result.stdout or '')
        if (cwd is None and result.return_code and 'OCI runtime exec failed' in error
                and 'chdir to cwd' in error and 'no such file or directory' in error):
            # OCI failed before starting the command; safe to retry from root.
            return await super().exec(command, cwd='/', env=env,
                                      timeout_sec=timeout_sec, user=user)
        return result
