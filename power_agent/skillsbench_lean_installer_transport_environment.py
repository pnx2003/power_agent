"""Supply original resolved elan installer transport and pinned Lean toolchain."""
import asyncio
from pathlib import Path
import shlex
import tarfile
import tempfile

from power_agent.skillsbench_verifier_mapped_environment import SkillsBenchVerifierMappedArchiveEnvironment
from scripts.prepare_skills_lean_toolchain import prepare
from scripts.prepare_skills_original_elan import prepare as prepare_elan


class SkillsBenchLeanInstallerTransportArchiveEnvironment(SkillsBenchVerifierMappedArchiveEnvironment):
    async def _pull_image(self, image):
        if image != 'skillsbench-local/lean4-proof:v1.1':
            return await super()._pull_image(image)
        if await self._image_is_ready(image):
            return
        pinned = (self.environment_dir/'workspace/lean-toolchain').read_text().strip()
        assert pinned=='leanprover/lean4:nightly-2023-06-20'
        cache = await asyncio.to_thread(prepare)
        elan = await asyncio.to_thread(prepare_elan)
        original = (self.environment_dir/'Dockerfile').read_text()
        install = 'RUN elan toolchain install $(cat /app/workspace/lean-toolchain)'
        assert original.count(install)==1
        # The original installer currently installs elan 4.2.4, which resolves
        # this unchanged nightly reference through the lean4-nightly repository.
        # Its actual native lock path and a separate ELAN_HOME CLI proof show
        # that the cached original binaries must occupy this canonical path.
        destination = '/root/.elan/toolchains/leanprover--lean4-nightly---nightly-2023-06-20'
        prepared = original.replace(install, 'COPY pinned-public-toolchain '+destination+'\n\n'+install)
        start = prepared.index('RUN curl -L -o /tmp/elan-v3.1.1.zip')
        end = prepared.index('\nENV PATH=', start)
        unchanged_run_body = prepared[start+4:end]
        cached_run = ('COPY pinned-public-elan /opt/skills-public-elan\n\n'
                      'RUN export PATH="/opt/skills-public-elan/transport:$PATH"; '
                      +unchanged_run_body+' && rm -rf /opt/skills-public-elan')
        prepared = prepared[:start]+cached_run+prepared[end:]
        remote = '/tmp/skillsbench-lean-installer-build'
        with tempfile.TemporaryDirectory() as directory:
            archive = Path(directory)/'context.tar.gz'
            with tarfile.open(archive,'w:gz',compresslevel=1) as stream:
                for child in self.environment_dir.iterdir():
                    if child.name=='Dockerfile':
                        continue
                    stream.add(child,arcname=child.name)
                dockerfile = Path(directory)/'Dockerfile'
                dockerfile.write_text(prepared)
                stream.add(dockerfile,arcname='Dockerfile')
                stream.add(cache['toolchain_dir'],arcname='pinned-public-toolchain')
                stream.add(elan['original_source_zip'],arcname='pinned-public-elan/elan-v3.1.1.zip')
                stream.add(elan['binary_archive'],arcname='pinned-public-elan/elan-x86_64-unknown-linux-gnu.tar.gz')
                stream.add(elan['transport_wrapper'],arcname='pinned-public-elan/transport/curl')
            await self._upload_to_vm(str(archive),remote+'.tar.gz')
        unpack = await self._vm_exec(f'mkdir -p {remote} && tar -xf {remote}.tar.gz -C {remote}',timeout_sec=120)
        if unpack.return_code:
            raise RuntimeError('Could not unpack original Lean context and fixed public dependency')
        command = f'sudo docker build -t {shlex.quote(image)} {remote}'
        script = f'({command}) > {remote}.log 2>&1; echo $? > {remote}.rc'
        start = await self._vm_exec('nohup bash -c '+shlex.quote(script)+' >/dev/null 2>&1 < /dev/null &',timeout_sec=30)
        if start.return_code:
            raise RuntimeError('Could not start pinned Lean image build')
        self.logger.info('[skills-lean-installer-cache] original installer source and resolved4.2.4 supplied by RUN-only public URL cache; original install/default/version/lake build retained')
        while True:
            probe = await self._vm_exec(f'if test -f {remote}.rc; then cat {remote}.rc; else echo RUNNING; fi',timeout_sec=30)
            code = (probe.stdout or '').strip()
            if code!='RUNNING':
                if code!='0':
                    output = await self._vm_exec(f'tail -c 1500 {remote}.log',timeout_sec=30)
                    raise RuntimeError('Original Lean build with cached public toolchain failed: '+(output.stdout or ''))
                return
            await asyncio.sleep(5)
