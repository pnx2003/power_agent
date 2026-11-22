"""Use the established AgentBay command transport with Pier's separate verifier."""
import asyncio
import json
import shlex
import sys
from pathlib import Path

LEGACY = Path('/cpfs01/pnx/terminal-bench-2-1')
sys.path.insert(0, str(LEGACY))
# Keep the mature SDK upload/download and bounded command implementation.
# Pier uses the same environment protocol; only its base/result types differ.
_source = (LEGACY/'pnx/agentbay_env.py').read_text()
_source = _source.replace('from harbor.environments.base import', 'from pier.environments.base import')
_source = _source.replace('from harbor.environments.capabilities import', 'from pier.environments.capabilities import')
exec(compile(_source, str(LEGACY/'pnx/agentbay_env.py'), 'exec'))

class DeepSWEEnvironment(AgentBayEnvironment):
    async def _upload_to_vm(self, local_path, vm_path):
        import re
        for attempt in range(3):
            result = await asyncio.to_thread(self._session.file_system.upload_file,
                local_path=str(local_path), remote_path=vm_path, wait_timeout=1800)
            if result.success:return
            error = re.sub(r'https?://\S+', '<private-url>', str(result.error_message))[:300]
            self.logger.warning('DeepSWE artifact transfer %s bytes=%s HTTP=%s attempt=%s: %s',
                Path(local_path).name,Path(local_path).stat().st_size,result.http_status,attempt+1,error)
            await asyncio.sleep(3*(attempt+1))
        raise RuntimeError('DeepSWE artifact synchronization failed: '+error)

    def __init__(self, *args, existing_session_id=None, **kwargs):
        self.existing_session_id = existing_session_id
        kwargs.update(shared_vm=False, image_id='imgc-0ab5tdsjesr71dh6e',
                      policy_id='mpg-04poml0tun4ybnp3k', keep_session=bool(existing_session_id),
                      pull_timeout_sec=1800, pull_max_attempts=2)
        super().__init__(*args, **kwargs)

    @classmethod
    def preflight(cls):
        return

    async def _start_legacy(self):
        if not self.existing_session_id:
            return await super()._start_legacy()
        from agentbay import AgentBay
        self._client = AgentBay(api_key=self._ab_api_key)
        self._session = await asyncio.to_thread(self._client.get, self.existing_session_id)
        self._session = self._session.session
        if self._session is None:
            raise RuntimeError('Dedicated benchmark VM is unavailable')
        self._container_name = 'deepswe-' + self.session_id.replace('_', '-').lower()
        self._docker_installed = True
        self._start_keepalive()
        image = self._resolve_image()
        await self._pull_image(image)
        await self._run_container(image)

    async def _configure_container_package_mirrors(self):
        # DeepSWE's published images already contain their exact dependencies.
        # Do not install TerminalBench packages or edit the official grader.
        return

    async def _after_container_started(self):
        # Agent contents come from the published task image. The separate
        # verifier's exact Dockerfile places its context under /tests.
        return

    async def _pull_image(self, image):
        # The VM's CloudFront route resets while the controller can fetch ECR.
        # Cache the original published image once, then load the same archive.
        import fcntl, os, subprocess, tarfile, tempfile
        if not image:
            dockerfile=self.environment_dir/'Dockerfile'
            base=next(line.split()[1] for line in dockerfile.read_text().splitlines() if line.strip().startswith('FROM '))
            await self._pull_image(base)
            context='/tmp/deepswe-context-'+self.session_id
            with tempfile.TemporaryDirectory() as temp:
                path=Path(temp)/'context.tar'
                with tarfile.open(path,'w') as stream:
                    for child in sorted(self.environment_dir.iterdir()):stream.add(child,arcname=child.name)
                await self._upload_to_vm(str(path),context+'.tar')
            name='local/deepswe-verifier:'+self.session_id.replace('_','-').lower()
            command='mkdir -p '+shlex.quote(context)+' && tar -xf '+shlex.quote(context+'.tar')+' -C '+shlex.quote(context)+' && sudo docker build --network none -t '+shlex.quote(name)+' '+shlex.quote(context)
            result=await self._vm_exec(command,timeout_sec=600)
            if result.return_code:raise RuntimeError('Original separate-verifier Dockerfile failed to build')
            self._docker_image_override=name
            return
        if await self._image_is_ready(image):
            return
        root=Path('/cpfs01/pnx/power_agent')
        cache=root/'artifacts/new_benchmarks_round537_20261106/deepswe_images'
        cache.mkdir(exist_ok=True)
        tag=image.rsplit(':',1)[-1]
        archive=cache/(tag+'.tar')
        def fetch():
            with (cache/(tag+'.lock')).open('a') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                if archive.exists():return
                env={k:v for k,v in os.environ.items() if k.lower() not in ('http_proxy','https_proxy','all_proxy')}
                part=archive.with_suffix('.partial')
                with (cache/(tag+'.log')).open('ab') as log:
                    result=subprocess.run([str(cache.parent/'crane'),'pull','--platform','linux/amd64',image,str(part)],env=env,stdout=log,stderr=log,timeout=1500)
                if result.returncode:raise RuntimeError('Published ECR image download failed; see image-cache log')
                part.replace(archive)
        await asyncio.to_thread(fetch)
        # This session belongs to this benchmark. Clear unrelated preloaded
        # images only when no task container is running and space is low.
        await self._vm_exec('if [ -z "$(sudo docker ps -q)" ] && [ "$(df --output=avail -BG / | tail -1 | tr -dc 0-9)" -lt 24 ]; then sudo docker image prune -af >/tmp/deepswe-prune.log; fi',timeout_sec=180)
        remote='/tmp/deepswe-'+tag+'.tar'
        await self._upload_to_vm(str(archive),remote)
        result=await self._vm_exec('sudo docker load -i '+shlex.quote(remote)+' && rm -f '+shlex.quote(remote),timeout_sec=900)
        if result.return_code or not await self._image_is_ready(image):
            raise RuntimeError('Published image archive did not load correctly')

    async def _run_container(self, image):
        image=image or self._resolve_image()
        config = self.task_env_config
        args = ['sudo', 'docker', 'run', '-d', '--name', self._container_name,
                '--network', 'none', '--cpus', str(config.cpus),
                '--memory', str(config.memory_mb)+'m', '-it', '--restart', 'no', image]
        result = await self._vm_exec(shlex.join(args), timeout_sec=120)
        if result.return_code:
            raise RuntimeError('Official task image could not start: '+str(result.stderr or result.stdout)[-1000:])
        await self._require_container_running('official image startup')
        await self._ensure_convention_dirs()

    async def upload_dir(self, source_dir, target_dir):
        # Bypass the legacy TB-specific test.sh rewrite. Copy the original tree.
        import tempfile, tarfile, time
        with tempfile.TemporaryDirectory() as temp:
            archive = Path(temp)/'files.tar'
            with tarfile.open(archive, 'w') as stream:
                for child in sorted(Path(source_dir).iterdir()):
                    stream.add(child, arcname=child.name)
            remote = '/tmp/deepswe-upload-'+str(time.time_ns())+'.tar'
            await self._upload_to_vm(str(archive), remote)
            command = ('sudo docker exec '+shlex.quote(self._container_name)+' mkdir -p '+shlex.quote(target_dir)
                       +' && sudo docker cp '+shlex.quote(remote)+' '+shlex.quote(self._container_name)+':/tmp/deepswe-upload.tar'
                       +' && sudo docker exec '+shlex.quote(self._container_name)+' tar -xf /tmp/deepswe-upload.tar -C '+shlex.quote(target_dir)
                       +' && rm -f '+shlex.quote(remote))
            result = await self._vm_exec(command, timeout_sec=300)
            if result.return_code:
                raise RuntimeError('Task file transfer failed')

from pier.agents.base import BaseAgent

class NoOpAgent(BaseAgent):
    @staticmethod
    def name(): return 'infrastructure-noop'
    def version(self): return '1'
    async def setup(self, environment): pass
    async def run(self, instruction, environment, context):
        # This is an evaluator diagnostic, never an experimental Base rollout.
        await environment.exec('git -C /app status --short', timeout_sec=30)
