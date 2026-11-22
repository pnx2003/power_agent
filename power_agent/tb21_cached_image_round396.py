"""Use the 83 unchanged task images preloaded in the dedicated TB VM image."""
import json
import shlex
from scripts.hybrid_refill_environment_round302 import CachedHybridRefillEnvironment

IMAGE_ID='imgc-0a9mg5mbmb15pawcw'

class PreloadedTerminalEnvironment(CachedHybridRefillEnvironment):
    async def _ensure_docker(self):
        if self._docker_installed:return
        result=await self._vm_exec("sudo docker info --format '{{json .Driver}}|{{json .ServerVersion}}'",timeout_sec=30)
        if result.return_code:raise RuntimeError('Preloaded TB Docker daemon is not ready')
        self._docker_installed=True
        self.record('preloaded-docker-round396.json',dict(info=result.stdout.strip(),daemon_configuration_preserved=True))

    async def _pull_image(self,image):
        source=self.original_published_image.removeprefix('registry-1.docker.io/').removeprefix('docker.io/')
        check=await self._vm_exec('sudo docker image inspect '+shlex.quote(source)+' >/dev/null',timeout_sec=30)
        if check.return_code:raise RuntimeError('Required published task tag is absent from preloaded TB image: '+source)
        tagged=await self._vm_exec('sudo docker tag '+shlex.quote(source)+' '+shlex.quote(image),timeout_sec=30)
        if tagged.return_code:raise RuntimeError('Could not alias preloaded task image')
        # Each trial owns a fresh VM. Other cached tasks would leave only16GB
        # free and prevent the existing20GB snapshot allowance from working.
        cleanup_script="""import json,subprocess
keep=set(json.loads(KEEP_JSON))
p=subprocess.run(['sudo','docker','image','ls','--format','{{.Repository}}:{{.Tag}}'],capture_output=True,text=True,check=True)
remove=[tag for tag in p.stdout.splitlines() if tag not in keep and '<none>' not in tag]
if remove:subprocess.run(['sudo','docker','image','rm']+remove,check=True,stdout=subprocess.DEVNULL)
subprocess.run(['sudo','docker','image','prune','-f'],check=True,stdout=subprocess.DEVNULL)
subprocess.run(['df','-h','/'])
""".replace('KEEP_JSON',repr(json.dumps([source,image])))
        cleanup=await self._vm_exec('python3 -c '+shlex.quote(cleanup_script),timeout_sec=180)
        if cleanup.return_code:raise RuntimeError('Could not release unused cached task layers: '+(cleanup.stderr or '')[-500:])
        record=dict(image_id=IMAGE_ID,source=self.original_published_image,requested_image=image,
            phase='original_image_loaded',image_rebuilt=False,transport='preloaded local Docker image',
            archive_upload=False,registry_pull=False,disk_after_cleanup=cleanup.stdout,
            unused_task_images_removed_on_this_dedicated_vm=True)
        self.record('original-image-relay.json',record)
        self.record('cached-image-round396.json',record)
        self.logger.info('[round396] original task image loaded from local cache; no pull or archive upload')
