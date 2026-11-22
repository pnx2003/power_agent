"""Fresh original offline Skills task: provider preparation, then original no-network."""
import asyncio
from datetime import datetime,timezone
import json
from pathlib import Path
import shlex
from loguru import logger
from harbor.models.task.task import Task
from harbor.models.trial.paths import TrialPaths
from power_agent.skillsbench_prepared_network_environment import SkillsBenchPreparedNetworkArchiveEnvironment
logger.remove();logger.disable('agentbay')
ROOT=Path('/cpfs01/pnx/power_agent')
TARGET=ROOT/'artifacts/skills_offline_package_native_20261011.json'

async def main():
    manifest=json.loads((ROOT/'artifacts/v83_skillsbench_launch_20261011.json').read_text())
    cell=next(c for c in manifest['cells'] if c['task']=='bike-rebalance')
    cfg=json.loads(Path(cell['config']).read_text())
    task=Task(ROOT/'artifacts/v83_skillsbench_tasks_20261011'/cell['task'])
    paths=TrialPaths(ROOT/'artifacts/skills_offline_package_native_20261011');paths.trial_dir.mkdir(parents=True,exist_ok=True)
    out=dict(at=datetime.now(timezone.utc).isoformat(),phase='preparing_fresh_VM',task=cell['task'],original_network_policy=task.config.environment.resolve_baseline().model_dump(mode='json'),actor_called=False,original_official_tests_modified=False,original_package_names_unchanged=True)
    def save():TARGET.write_text(json.dumps(out,indent=2)+'\n')
    class ObservedEnvironment(SkillsBenchPreparedNetworkArchiveEnvironment):
        async def _create_session_with_backoff(self):
            out['phase']='allocating_fresh_VM';save();session=await super()._create_session_with_backoff();out['phase']='fresh_VM_allocated';save();return session
        async def _pull_image(self,image):
            out['phase']='native_archive_transport';save();await super()._pull_image(image);out['phase']='native_archive_ready';save()
        async def _configure_container_package_mirrors(self):
            out['phase']='original_packages_on_preparation_only_bridge';save();await super()._configure_container_package_mirrors();out['phase']='offline_network_restored';save()
    env=ObservedEnvironment(environment_dir=task.paths.environment_dir,environment_name='original-skills-offline-package-control',session_id='original-skills-offline-package-control-20261011',trial_paths=paths,task_env_config=task.config.environment,network_policy=task.config.environment.resolve_baseline(),**cfg['environment']['kwargs'])
    save()
    try:
        async with asyncio.timeout(1200):await env.start(force_build=False)
        network=await env._vm_exec('sudo docker inspect -f '+shlex.quote('{{.HostConfig.NetworkMode}}|{{json .NetworkSettings.Networks}}')+' '+shlex.quote(env._container_name),timeout_sec=30)
        out['native_docker_network_after_prepare']=(network.stdout or '').strip()
        check=await env.exec("test -f /tmp/harbor-package-setup.ready && tmux -V && asciinema --version && dpkg-query -W -f='${Package} ${Version}\\n' tmux asciinema curl ca-certificates && echo PACKAGE_SETUP_CHECK_PASSED; echo ROUTES; cat /proc/net/route; echo CURL_OFFLINE_CHECK; curl --max-time 5 --connect-timeout 3 -sS -o /dev/null https://mirrors.aliyun.com/ubuntu/dists/noble/InRelease; echo CURL_OFFLINE_CODE=$?; test -L /verifier && ! test -f /verifier/test_outputs.py && echo MAPPING_READY_NO_EARLY_TESTS",timeout_sec=30)
        out['native_package_and_offline_probe']=(check.stdout or '')+(check.stderr or '')
        # HostConfig stores Docker's original create-time mode, not current
        # connectivity after network disconnect. The active networks are the
        # authoritative runtime evidence, corroborated by routes and curl.
        out['original_network_restored']=json.loads(out['native_docker_network_after_prepare'].split('|',1)[1])=={}
        out['package_setup_passed']='PACKAGE_SETUP_CHECK_PASSED' in out['native_package_and_offline_probe']
        out['no_early_hidden_tests']='MAPPING_READY_NO_EARLY_TESTS' in out['native_package_and_offline_probe']
        out['outside_connection_blocked']='CURL_OFFLINE_CODE=' in out['native_package_and_offline_probe'] and 'CURL_OFFLINE_CODE=0' not in out['native_package_and_offline_probe']
        out.update(phase='completed',native_passed=all(out[k] for k in ['original_network_restored','package_setup_passed','no_early_hidden_tests','outside_connection_blocked']))
        assert out['native_passed'];save()
    except Exception as error:
        out.update(phase='probe_failed',error_type=type(error).__name__);save();raise
    finally:
        try:await env.stop(delete=True)
        finally:out['ended_at']=datetime.now(timezone.utc).isoformat();save()
    print(json.dumps(out),flush=True)

if __name__=='__main__':asyncio.run(main())
