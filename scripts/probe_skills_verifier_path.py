"""Fresh original image, saved original actor output, and unmodified Harbor verifier."""
import asyncio
from datetime import datetime,timezone
import json
from pathlib import Path
from loguru import logger
from harbor.models.task.task import Task
from harbor.models.trial.paths import TrialPaths
from harbor.verifier.verifier import Verifier
from power_agent.skillsbench_verifier_mapped_environment import SkillsBenchVerifierMappedArchiveEnvironment
logger.remove();logger.disable('agentbay')
ROOT=Path('/cpfs01/pnx/power_agent')
TARGET=ROOT/'artifacts/skills_verifier_path_native_20261011.json'


async def main():
    m=json.loads((ROOT/'artifacts/v83_skillsbench_launch_20261011.json').read_text())
    cell=next(c for c in m['cells'] if c['task']=='exceltable-in-ppt')
    cfg=json.loads(Path(cell['config']).read_text())
    source_result=next(Path(cell['job']).glob('*/result.json'))
    result=json.loads(source_result.read_text())
    output=source_result.parent/'verifier/results.pptx';assert output.is_file()
    task=Task(ROOT/'artifacts/v83_skillsbench_tasks_20261011'/cell['task'])
    paths=TrialPaths(ROOT/'artifacts/skills_verifier_path_native_20261011')
    paths.trial_dir.mkdir(parents=True,exist_ok=True);paths.verifier_dir.mkdir(parents=True,exist_ok=True)
    out=dict(at=datetime.now(timezone.utc).isoformat(),phase='preparing_fresh_VM',task=cell['task'],original_result=str(source_result),original_reported_reward=result['verifier_result']['rewards'],original_actor_usage={k:result['agent_result'].get(k) for k in ['n_input_tokens','n_output_tokens','n_cache_tokens','cost_usd']},actor_rerun=False,original_result_modified=False,official_test_content_modified=False,official_verifier_timeout_sec=task.config.verifier.timeout_sec)
    def save():TARGET.write_text(json.dumps(out,indent=2)+'\n')
    class ObservedEnvironment(SkillsBenchVerifierMappedArchiveEnvironment):
        async def _create_session_with_backoff(self):
            out['phase']='allocating_fresh_VM';save()
            session=await super()._create_session_with_backoff()
            out['phase']='fresh_VM_allocated';save();return session
        async def _pull_image(self,image):
            out['phase']='native_archive_transport';save();await super()._pull_image(image)
            out['phase']='native_archive_ready';save()
        async def _after_container_started(self):
            out['phase']='mapping_official_verifier_directory';save();await super()._after_container_started()
    env=ObservedEnvironment(environment_dir=task.paths.environment_dir,environment_name='original-skills-verifier-positive-control',session_id='original-skills-verifier-positive-control-20261011',trial_paths=paths,task_env_config=task.config.environment,**cfg['environment']['kwargs'])
    save()
    try:
        async with asyncio.timeout(1200):await env.start(force_build=False)
        check=await env.exec('test -L /verifier && test "$(readlink /verifier)" = /tests && '
            '! test -f /verifier/test_outputs.py && echo TESTS_ABSENT_BEFORE_VERIFIER',timeout_sec=30)
        out['path_mapping_and_no_early_hidden_tests']=check.return_code==0 and 'TESTS_ABSENT_BEFORE_VERIFIER' in (check.stdout or '');assert out['path_mapping_and_no_early_hidden_tests']
        await env.upload_file(output,'/root/results.pptx')
        out['phase']='running_unmodified_official_verifier';save()
        async with asyncio.timeout(task.config.verifier.timeout_sec):
            verified=await Verifier(task=task,trial_paths=paths,environment=env).verify()
        text=paths.test_stdout_path.read_text(errors='replace')
        ctrf=json.loads((paths.verifier_dir/'ctrf.json').read_text())
        summary=ctrf['results']['summary']
        out.update(phase='completed',corrected_verifier_result=verified.model_dump(mode='json'),test_summary=summary,
            official_tests_collected=summary.get('tests',0)>0,reported_original_reward_retained=True)
        out['mapping_native_passed']=out['path_mapping_and_no_early_hidden_tests'] and out['official_tests_collected'] and 'file or directory not found: /verifier/' not in text
        save()
    except Exception as error:
        out.update(phase='probe_failed',error_type=type(error).__name__);save();raise
    finally:
        try:await env.stop(delete=True)
        finally:out['ended_at']=datetime.now(timezone.utc).isoformat();save()
    print(json.dumps({k:v for k,v in out.items() if k!='original_actor_usage'}),flush=True)


if __name__=='__main__':asyncio.run(main())
