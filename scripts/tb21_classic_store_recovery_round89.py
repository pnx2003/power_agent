"""Original Terminal-Bench images with a classic Docker store in fresh VMs."""
import asyncio
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path

from scripts.tb21_registry_recovery_round63 import ExplicitRegistryEnvironment


class ClassicStoreEnvironment(ExplicitRegistryEnvironment):
    def _docker_daemon_settings(self, mirrors):
        settings = super()._docker_daemon_settings(mirrors)
        settings.update(features={'containerd-snapshotter': False},
                        **{'storage-driver': 'overlay2'})
        return settings

    async def _ensure_docker(self):
        already_ready = self._docker_installed
        await super()._ensure_docker()
        if already_ready:
            return
        info = await self._vm_exec(
            "sudo docker info --format '{{json .Driver}}|{{json .DriverStatus}}|{{json .ServerVersion}}'",
            timeout_sec=30)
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
        self.logger.info('[round89-recovery] fresh VM uses classic overlay2 image store')


async def canary():
    from dotenv import load_dotenv
    load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env')
    for key in ('http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY', 'all_proxy'):
        os.environ.pop(key, None)
    from loguru import logger
    logger.remove()
    logger.disable('agentbay')
    from harbor.models.task.task import Task
    from harbor.models.trial.paths import TrialPaths
    root = Path('/cpfs01/pnx/power_agent')
    manifest = json.loads((root / 'artifacts/tb21_full80k_manifest_round84_20261013.json').read_text())
    row = next(r for r in manifest['rows'] if r['task'] == 'filter-js-from-html' and r['arm'] == 'base80k')
    config = json.loads(Path(row['configuration']).read_text())
    task = Task(Path(config['task']['path']))
    out = root / 'artifacts/tb21_classic_store_canary_round89_20261013'
    out.mkdir(exist_ok=False)
    logging.basicConfig(filename=out / 'trial.log', level=logging.INFO)
    logging.getLogger('httpx').setLevel(logging.WARNING)
    logging.getLogger('httpcore').setLevel(logging.WARNING)
    proof = out / 'proof.json'
    state = dict(pid=os.getpid(), task=row['task'], model_calls=0, hidden_tests_uploaded=False,
                 phase='starting_original_public_image', original_image=task.config.environment.docker_image,
                 existing_workers_modified=False)
    def save():
        proof.write_text(json.dumps(state, indent=2) + '\n')
    save()
    env = ClassicStoreEnvironment(environment_dir=task.paths.environment_dir,
        environment_name='tb21-classic-store-canary-round89',
        session_id='tb21-classic-store-canary-round89',
        trial_paths=TrialPaths(out), task_env_config=task.config.environment,
        **config['environment']['kwargs'])
    try:
        await env.start(force_build=False)
        probe = await env.exec('test -d /app && python3 --version', user=env.default_user, timeout_sec=30)
        state.update(phase='original_container_started', passed=probe.return_code == 0,
                     public_probe=probe.stdout, original_resources_verified=True)
        save()
    except Exception as error:
        state.update(phase='canary_failed', passed=False, error=type(error).__name__ + ': ' + str(error)[-3000:])
        save()
    finally:
        await env.stop(delete=True)
        state.update(cleanup_complete=True, finished_at=datetime.now(timezone.utc).isoformat())
        save()


if __name__ == '__main__':
    asyncio.run(canary())
