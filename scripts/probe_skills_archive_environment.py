"""Fresh VM: actual new environment class, original public task image and skills upload."""
import asyncio
from datetime import datetime,timezone
import json
from pathlib import Path

from loguru import logger
from harbor.models.task.task import Task
from harbor.models.trial.paths import TrialPaths
from power_agent.skillsbench_archive_environment import SkillsBenchArchiveEnvironment

logger.remove();logger.disable('agentbay')
ROOT=Path('/cpfs01/pnx/power_agent')


async def main():
    source=json.loads((ROOT/'artifacts/skills_public_image_archive_20261011.json').read_text())
    cache=ROOT/'artifacts/skills_public_image_cache_20261011'/source['image'].rsplit(':',1)[1]
    cache.mkdir(exist_ok=True);(cache/'archive.json').write_text(json.dumps(source,indent=2)+'\n')
    m=json.loads((ROOT/'artifacts/v83_skillsbench_launch_20261011.json').read_text())
    cell=next(c for c in m['cells'] if c['task']=='crystallographic-wyckoff-position-analysis')
    cfg=json.loads(Path(cell['config']).read_text())
    task=Task(ROOT/'artifacts/v83_skillsbench_tasks_20261011'/cell['task'])
    paths=TrialPaths(ROOT/'artifacts/skills_archive_environment_native_20261011')
    paths.trial_dir.mkdir(parents=True,exist_ok=True)
    out=dict(at=datetime.now(timezone.utc).isoformat(),phase='preparing_fresh_VM',
        benchmark_reward_claim=False,original_actor_changed=False,original_queue_job_modified=False)
    target=ROOT/'artifacts/skills_archive_environment_native_20261011.json'
    def save():target.write_text(json.dumps(out,indent=2)+'\n')
    def phase(name):
        out['phase']=name
        out.setdefault('stages',[]).append(dict(phase=name,at=datetime.now(timezone.utc).isoformat()))
        save()
    class ObservedArchiveEnvironment(SkillsBenchArchiveEnvironment):
        async def _create_session_with_backoff(self):
            phase('allocating_fresh_VM')
            session=await super()._create_session_with_backoff()
            phase('fresh_VM_allocated')
            return session
        async def _ensure_docker(self):
            phase('preparing_docker')
            await super()._ensure_docker()
            phase('docker_ready')
        async def _pull_image(self,image):
            phase('transporting_public_archive')
            await super()._pull_image(image)
            phase('public_image_ready')
        async def _run_container(self,image):
            phase('starting_original_container')
            await super()._run_container(image)
            phase('original_container_running')
        async def _after_container_started(self):
            phase('installing_original_skills')
            await super()._after_container_started()
            phase('original_skills_installed')
    env=ObservedArchiveEnvironment(environment_dir=task.paths.environment_dir,
        environment_name='public-archive-environment-positive-control',
        session_id='public-archive-environment-positive-control-20261011',
        trial_paths=paths,task_env_config=task.config.environment,**cfg['environment']['kwargs'])
    save()
    try:
        async with asyncio.timeout(600):
            await env.start(force_build=False)
            out['phase']='environment_started';save()
            result=await env.exec("python3 -c 'print(\"ARCHIVE_ENVIRONMENT_READY\")'",timeout_sec=30)
            skills=await env.exec('test -d /skills && echo SKILLS_INSTALLED',timeout_sec=30)
            out.update(phase='completed',container_probe_passed=result.return_code==0 and 'ARCHIVE_ENVIRONMENT_READY' in (result.stdout or ''),
                skills_installed=skills.return_code==0 and 'SKILLS_INSTALLED' in (skills.stdout or ''),
                passed=result.return_code==0 and skills.return_code==0)
    except Exception as error:
        out.update(phase='probe_failed',error_type=type(error).__name__);save();raise
    finally:
        try:
            await env.stop(delete=True)
            out['cleanup_completed']=True
        finally:
            out['ended_at']=datetime.now(timezone.utc).isoformat();save()
    print(json.dumps(out),flush=True)


if __name__=='__main__':asyncio.run(main())
