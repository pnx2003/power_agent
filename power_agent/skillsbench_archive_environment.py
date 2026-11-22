"""Transport unchanged published Skills images through local cache and SDK OSS."""
import asyncio
import fcntl
from pathlib import Path
import shlex
import time

from pnx.agentbay_env import AgentBayImagePreflightError
from power_agent.skillsbench_environment import SkillsBenchEnvironment
from scripts.prepare_skills_public_image_archive import prepare_archive


class SkillsBenchArchiveEnvironment(SkillsBenchEnvironment):
    def __init__(self,*args,image_archive_cache='/cpfs01/pnx/power_agent/artifacts/skills_public_image_cache_20261011',
                 image_archive_proxy='http://127.0.0.1:7897',**kwargs):
        self._image_archive_cache=Path(image_archive_cache)
        self._image_archive_proxy=image_archive_proxy
        super().__init__(*args,**kwargs)

    def _prepare_archive(self,image):
        # Two export workers share proxy/CPU bandwidth across all job processes.
        # The slot covers cache creation, so concurrent users see a finished tar.
        self._image_archive_cache.mkdir(parents=True,exist_ok=True)
        files=[(self._image_archive_cache/f'export-slot{i}.lock').open('a') for i in range(2)]
        selected=None
        try:
            while selected is None:
                for f in files:
                    try:fcntl.flock(f.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB);selected=f;break
                    except BlockingIOError:pass
                if selected is None:time.sleep(1)
            image_lock=self._image_archive_cache/(image.rsplit(':',1)[1]+'.lock')
            with image_lock.open('a') as lock:
                fcntl.flock(lock.fileno(),fcntl.LOCK_EX)
                return prepare_archive(image,self._image_archive_cache,self._image_archive_proxy)
        finally:
            for f in files:f.close()

    async def _pull_image(self,image):
        if not image.startswith('ghcr.io/pnx2003/skillsbench:'):
            return await super()._pull_image(image)
        if await self._image_is_ready(image):return
        self.logger.info(f'[skills-archive] preparing unchanged public image={image}')
        archive=await asyncio.to_thread(self._prepare_archive,image)
        prefix=await asyncio.to_thread(self._session.file_system.get_file_transfer_context_path)
        if not prefix:raise AgentBayImagePreflightError('SDK image transfer context unavailable')
        remote=prefix.rstrip('/')+'/skills-image.tar.gz'
        self._session.file_system._ensure_file_transfer()._http_timeout=600.
        upload=await asyncio.to_thread(self._session.file_system.upload_file,archive['archive'],remote,
            wait=True,wait_timeout=300.,poll_interval=3.)
        if not upload.success:raise AgentBayImagePreflightError('SDK public-image archive transfer failed')
        self.logger.info(f'[skills-archive] transferred image={image} bytes={upload.bytes_sent}')
        log='/tmp/skills_archive_import.log';rc='/tmp/skills_archive_import.rc'
        script='sudo docker load --input '+shlex.quote(remote)+' > '+log+' 2>&1\necho $? > '+rc
        launched=await self._vm_exec('setsid sh -c '+shlex.quote(script)+' >/dev/null 2>&1 &',timeout_sec=30)
        if launched.return_code:raise AgentBayImagePreflightError('Native archive import failed to launch')
        while True:
            check=await self._vm_exec('cat '+rc+' 2>/dev/null || true',timeout_sec=30)
            code=(check.stdout or '').strip()
            if code.isdigit():break
            await asyncio.sleep(5)
        if code!='0' or not await self._image_is_ready(image):
            raise AgentBayImagePreflightError('Native public-image archive import did not produce the required image')
        await self._vm_exec('rm -f '+shlex.quote(remote),timeout_sec=30)
        self.logger.info(f'[skills-archive] native image ready image={image}')
