"""One no-actor native proof of the fixed original Lean public dependency."""
import asyncio
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import time

from dotenv import load_dotenv
from loguru import logger
from harbor.models.task.task import Task
from harbor.models.trial.paths import TrialPaths
from power_agent.skillsbench_lean_installer_transport_environment import SkillsBenchLeanInstallerTransportArchiveEnvironment
from scripts.prepare_skills_lean_toolchain import CACHE

ROOT=Path('/cpfs01/pnx/power_agent')
OUTPUT=ROOT/'artifacts/skills_lean_installer_transport_native_proof_20261012.json'


async def main():
    load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env')
    for key in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','all_proxy'):
        os.environ.pop(key,None)
    logger.remove();logger.disable('agentbay')
    m=json.loads((ROOT/'artifacts/v83_skillsbench_launch_20261011.json').read_text())
    cell=next(c for c in m['cells']if c['task']=='lean4-proof')
    cfg=json.loads(Path(cell['config']).read_text())
    task=Task(ROOT/'artifacts/v83_skillsbench_tasks_20261011/lean4-proof')
    original={p.relative_to(task.paths.environment_dir):p.read_bytes()for p in task.paths.environment_dir.rglob('*')if p.is_file()}
    tests={p.relative_to(task.paths.tests_dir):p.read_bytes()for p in task.paths.tests_dir.rglob('*')if p.is_file()}
    report=dict(at=datetime.now(timezone.utc).isoformat(),phase='waiting_public_toolchain_cache',actor_calls=0,
                model_calls=0,VM_calls=0,original_public_GHCR_tag_exists=False,
                public_GHCR_metadata_HTTP_status=404,original_pinned_toolchain='leanprover/lean4:nightly-2023-06-20',
                proxies_unset=True,official_tests_uploaded=False,original_actor_rerun=False,passed=False)
    def save():OUTPUT.write_text(json.dumps(report,indent=2)+'\n')
    save();deadline=time.monotonic()+1800
    while not (CACHE/'cache.json').exists():
        if time.monotonic()>deadline:
            report.update(phase='public_cache_wait_expired_no_VM');save();return
        await asyncio.sleep(30)
    cache=json.loads((CACHE/'cache.json').read_text())
    report['public_cache_record']=str(CACHE/'cache.json')
    report['original_resolved_elan_cache_record']=str(ROOT/'artifacts/skills_lean_original_elan_cache_20261012/cache.json')
    paths=TrialPaths(ROOT/'artifacts/skills_lean_installer_transport_native_proof_20261012')
    paths.trial_dir.mkdir(parents=True,exist_ok=True)
    class Observed(SkillsBenchLeanInstallerTransportArchiveEnvironment):
        async def _create_session_with_backoff(self):
            session = await super()._create_session_with_backoff()
            report['native_session_id'] = session.session_id
            save()
            return session

        async def _pull_image(self,image):
            report['phase']='building_original_image_with_cached_pinned_public_toolchain';save()
            await super()._pull_image(image)
            report['phase']='original_image_build_completed';save()
        async def _configure_container_package_mirrors(self):
            report['phase']='native_container_package_setup';save()
            await super()._configure_container_package_mirrors()
            report['phase']='native_container_package_setup_completed';save()
    env=Observed(environment_dir=task.paths.environment_dir,environment_name='skills-lean-original-installer-transport-control',
                 session_id='skills-lean-original-installer-transport-control-20261012',trial_paths=paths,
                 task_env_config=task.config.environment,**cfg['environment']['kwargs'])
    report.update(phase='preparing_fresh_native_VM',VM_calls=1);save()
    try:
        async with asyncio.timeout(7200):
            await env.start(force_build=False)
            result=await env.exec('set -e; cd /app/workspace; elan --version; lean --version; lake --version; lake build Library; '
                'test -L /verifier; test ! -f /verifier/test_outputs.py; test -d /app/baseline; '
                'test ! -e /opt/skills-public-elan; case "$PATH" in *skills-public-elan*) exit 1;; esac; '
                'echo ORIGINAL_PINNED_LEAN_LAKE_LIBRARY_NATIVE_READY',user='root',timeout_sec=600)
        text=result.stdout or ''
        report.update(phase='completed',return_code=result.return_code,stdout=text,stderr=result.stderr,
                      exact_lean_version_preserved=cache['local_lean_version'] in text,
                      exact_lake_version_preserved=cache['local_lake_version'] in text,
                      original_resolved_elan_version_preserved='elan 4.2.4' in text,
                      installer_cache_and_wrapper_absent_from_actor=result.return_code==0,
                      original_lean_lake_library_execution_succeeded=result.return_code==0 and 'ORIGINAL_PINNED_LEAN_LAKE_LIBRARY_NATIVE_READY' in text,
                      original_environment_source_bytes_preserved=all(p.read_bytes()==original[p.relative_to(task.paths.environment_dir)]for p in task.paths.environment_dir.rglob('*')if p.is_file()),
                      original_official_tests_bytes_preserved=all(p.read_bytes()==tests[p.relative_to(task.paths.tests_dir)]for p in task.paths.tests_dir.rglob('*')if p.is_file()))
        report['passed']=all(report[k]for k in ('exact_lean_version_preserved','exact_lake_version_preserved','original_resolved_elan_version_preserved','installer_cache_and_wrapper_absent_from_actor','original_lean_lake_library_execution_succeeded','original_environment_source_bytes_preserved','original_official_tests_bytes_preserved'))
        save()
    except Exception as error:
        report.update(phase='native_proof_failed',error_type=type(error).__name__,
                      error_message=re.sub(r'https?://\S+','[network_endpoint]',str(error))[-1800:]);save()
    finally:
        try:
            await env.stop(delete=True)
            report['cleanup_complete']=True
        finally:
            report['ended_at']=datetime.now(timezone.utc).isoformat();save()
    print(json.dumps({k:v for k,v in report.items()if k not in ('stdout','stderr')}))


if __name__=='__main__':asyncio.run(main())
