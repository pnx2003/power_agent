"""Prepare Harbor tools on the original DNF-based Suricata image only."""
import shlex
from pnx.agentbay_env import AgentBayImagePreflightError
from power_agent.skillsbench_verifier_mapped_environment import SkillsBenchVerifierMappedArchiveEnvironment


class SkillsBenchSuricataDNFArchiveEnvironment(SkillsBenchVerifierMappedArchiveEnvironment):
    async def _configure_container_package_mirrors(self):
        if self.task_env_config.docker_image != 'ghcr.io/pnx2003/skillsbench:suricata-custom-exfil-v1.1':
            return await super()._configure_container_package_mirrors()
        # Keep the original image CMD, public fixtures and existing packages.
        # curl-minimal already implements curl; replacing it with curl conflicts.
        script = '''set -eu
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
command -v dnf
packages=""
command -v tmux >/dev/null || packages="$packages tmux"
command -v asciinema >/dev/null || packages="$packages asciinema"
command -v curl >/dev/null || packages="$packages curl-minimal"
if [ -n "$packages" ]; then
  dnf -y --setopt=install_weak_deps=False --setopt=timeout=90 --setopt=retries=2 install $packages
fi
command -v tmux && command -v asciinema && command -v curl
tmux -V
asciinema --version
echo SURICATA_HARBOR_DNF_TOOLS_READY
'''
        result = await self._exec_background('sh -c '+shlex.quote(script),
            cwd=None, env=None, user='root', deadline_sec=1800)
        output = (result.stdout or '')+(result.stderr or '')
        if result.return_code or 'SURICATA_HARBOR_DNF_TOOLS_READY' not in output:
            raise AgentBayImagePreflightError('Suricata task-scoped DNF Harbor tools failed: '+output[-3000:])
        # The original task pins uv 0.9.22; do not overwrite it with the
        # generic TerminalBench harness's cached uv 0.9.5 binary.
        checked = await self.exec('/root/.local/bin/uv --version && /root/.local/bin/uvx --version', timeout_sec=30)
        if checked.return_code or 'uv 0.9.22' not in (checked.stdout or ''):
            raise AgentBayImagePreflightError('Original Suricata uv 0.9.22 is missing')
        await self._require_container_running('task-scoped DNF dependency preparation')
