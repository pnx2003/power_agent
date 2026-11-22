"""Use the classic Docker image store in a fresh recovery VM."""
import json
from pathlib import Path

from scripts.tb21_registry_recovery_round63 import ExplicitRegistryEnvironment


class ClassicImageStoreRegistryEnvironment(ExplicitRegistryEnvironment):
    async def start(self, force_build):
        self._classic_image_store_ready = False
        return await super().start(force_build)

    async def _ensure_docker_installed(self):
        await super()._ensure_docker_installed()
        if getattr(self, '_classic_image_store_ready', False):
            return
        containers = await self._vm_exec('sudo docker ps -aq', timeout_sec=30)
        if containers.return_code or containers.stdout.strip():
            raise RuntimeError('Image store recovery requires a fresh VM without containers')
        command = """sudo python3 - <<'STORE'
import json
from pathlib import Path
path = Path('/etc/docker/daemon.json')
config = json.loads(path.read_text()) if path.exists() else {}
config.setdefault('features', {})['containerd-snapshotter'] = False
config['storage-driver'] = 'overlay2'
path.write_text(json.dumps(config) + '\\n')
STORE"""
        configured = await self._vm_exec(command, timeout_sec=30)
        if configured.return_code:
            raise RuntimeError('Classic image store configuration failed')
        restarted = await self._vm_exec('sudo systemctl restart docker', timeout_sec=60)
        if restarted.return_code:
            raise RuntimeError('Docker restart for image store recovery failed')
        info = await self._vm_exec(
            "sudo docker info --format '{{json .Driver}}|{{json .DriverStatus}}|{{json .ServerVersion}}'",
            timeout_sec=60)
        if info.return_code:
            raise RuntimeError('Docker image store readback failed')
        driver, status, version = [json.loads(part) for part in info.stdout.strip().split('|')]
        passed = driver == 'overlay2' and 'io.containerd.snapshotter.v1' not in str(status)
        record = dict(driver=driver, driver_status=status, server_version=version,
                      classic_image_store_verified=passed,
                      applies_before_task_container_creation=True,
                      task_image_or_agent_settings_modified=False)
        path = self.trial_paths.trial_dir / 'docker-store-readback.json'
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record, indent=2) + '\n')
        if not passed:
            raise RuntimeError('Docker did not use the classic image store')
        self._classic_image_store_ready = True
        self.logger.info('[round84-recovery] fresh VM uses classic overlay2 image store')
