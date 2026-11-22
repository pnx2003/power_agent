"""Load the unchanged published task image through the existing file relay."""
import json
from pathlib import Path
import shlex

from scripts.tb21_classic_store_recovery_round89 import ClassicStoreEnvironment


class ExecutionArchiveEnvironment(ClassicStoreEnvironment):
    def __init__(self, *args, original_archive, original_published_image, **kwargs):
        super().__init__(*args, **kwargs)
        self.original_archive = Path(original_archive)
        self.original_published_image = original_published_image

    async def _pull_image(self, image):
        if not self.original_archive.exists():
            from pnx.agentbay_env import AgentBayEnvironment
            # Cleanup may remove a historical relay archive. Fetch the same
            # published image rather than failing before any actor can run.
            await AgentBayEnvironment._pull_image(self,self.original_published_image)
            tagged = await self._vm_exec('sudo docker tag '+shlex.quote(self.original_published_image)
                +' '+shlex.quote(image),timeout_sec=30)
            if tagged.return_code or not await self._image_is_ready(image):
                raise RuntimeError('Published task image was not ready after registry pull')
            target=self.trial_paths.trial_dir/'original-image-relay.json'
            target.write_text(json.dumps(dict(source=self.original_published_image,
                requested_image=image,image_rebuilt=False,phase='original_image_loaded',
                transport='published registry image; historical relay archive absent'),indent=2)+'\n')
            return
        remote = '/tmp/round126-original-task-image.tar'
        record = dict(archive=str(self.original_archive), archive_bytes=self.original_archive.stat().st_size,
                      source=self.original_published_image, requested_image=image,
                      image_rebuilt=False, phase='uploading_original_archive')
        target = self.trial_paths.trial_dir / 'original-image-relay.json'
        target.write_text(json.dumps(record, indent=2) + '\n')
        await self._upload_to_vm(str(self.original_archive), remote)
        loaded = await self._vm_exec('sudo docker load --input ' + shlex.quote(remote), timeout_sec=1800)
        if loaded.return_code:
            raise RuntimeError('Original published image archive import failed: ' + (loaded.stderr or '')[-500:])
        tagged = await self._vm_exec('sudo docker tag ' + shlex.quote(self.original_published_image)
                                    + ' ' + shlex.quote(image), timeout_sec=30)
        if tagged.return_code or not await self._image_is_ready(image):
            raise RuntimeError('Original task image was not ready after archive load')
        record['phase'] = 'original_image_loaded'
        target.write_text(json.dumps(record, indent=2) + '\n')
