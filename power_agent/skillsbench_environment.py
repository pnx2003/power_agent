"""SkillsBench task images and skill files in the native MH environment."""
import asyncio,shlex,tarfile,tempfile
from pathlib import Path
from power_agent.rotating_mirror_environment import RefillAgentBayEnvironment

class SkillsBenchEnvironment(RefillAgentBayEnvironment):
    async def _pull_image(self,image):
        if not image.startswith('skillsbench-local/'):
            return await super()._pull_image(image)
        remote='/tmp/skillsbench-build'
        with tempfile.TemporaryDirectory() as td:
            archive=Path(td)/'context.tar'
            with tarfile.open(archive,'w') as tar:
                for child in self.environment_dir.iterdir():
                    tar.add(child,arcname=child.name)
            await self._upload_to_vm(str(archive),remote+'.tar')
        prepare=await self._vm_exec(f'mkdir -p {remote} && tar -xf {remote}.tar -C {remote}',timeout_sec=60)
        if prepare.return_code:raise RuntimeError('Could not unpack SkillsBench build context')
        command=f'sudo docker build -t {shlex.quote(image)} {remote}'
        # Detached build avoids AgentBay RPC duration limits. Harbor owns the deadline.
        script=f'({command}) > {remote}.log 2>&1; echo $? > {remote}.rc'
        start=await self._vm_exec('nohup bash -c '+shlex.quote(script)+' >/dev/null 2>&1 < /dev/null &',timeout_sec=30)
        if start.return_code:raise RuntimeError('Could not start SkillsBench image build')
        while True:
            probe=await self._vm_exec(f'if test -f {remote}.rc; then cat {remote}.rc; else echo RUNNING; fi',timeout_sec=30)
            value=(probe.stdout or '').strip()
            if value!='RUNNING':
                if value!='0':
                    tail=await self._vm_exec(f'tail -c 1500 {remote}.log',timeout_sec=30)
                    raise RuntimeError('SkillsBench image build failed: '+(tail.stdout or ''))
                return
            await asyncio.sleep(5)

    async def _after_container_started(self):
        skills=self.environment_dir/'skills'
        if skills.exists():await self.upload_dir(skills,'/skills')
