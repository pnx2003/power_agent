"""Fresh original drone image, original official tests, environment-only interpreter fix.

This no-actor control tests dependency setup and official execution, not accuracy.
"""
import asyncio
from datetime import datetime, timezone
import json
import os
from pathlib import Path

from dotenv import load_dotenv
from loguru import logger
from harbor.models.task.task import Task
from harbor.models.trial.paths import TrialPaths
from harbor.verifier.verifier import Verifier
from power_agent.skillsbench_verifier_python_environment import SkillsBenchVerifierPythonArchiveEnvironment

ROOT = Path('/cpfs01/pnx/power_agent')
TARGET = ROOT / 'artifacts/skills_drone_verifier_python_native_20261012.json'


async def main():
    load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env')
    for key in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','all_proxy'):
        os.environ.pop(key, None)
    logger.remove(); logger.disable('agentbay')
    manifest = json.loads((ROOT/'artifacts/v83_skillsbench_launch_20261011.json').read_text())
    cell = next(c for c in manifest['cells'] if c['task']=='drone-planning-control')
    cfg = json.loads(Path(cell['config']).read_text())
    task = Task(ROOT/'artifacts/v83_skillsbench_tasks_20261011'/cell['task'])
    original_tests = {p.name:p.read_bytes() for p in task.paths.tests_dir.iterdir() if p.is_file()}
    paths = TrialPaths(ROOT/'artifacts/skills_drone_verifier_python_native_20261012')
    paths.trial_dir.mkdir(parents=True,exist_ok=True);paths.verifier_dir.mkdir(parents=True,exist_ok=True)
    report = dict(at=datetime.now(timezone.utc).isoformat(),phase='preparing_fresh_VM',
                  task=cell['task'],actor_calls=0,model_calls=0,source_image='Original public GHCR drone image',
                  official_tests_modified=False,hidden_tests_uploaded_before_verifier=False,
                  environment_difference='UV_PYTHON=/usr/bin/python3.12 for official test.sh execution only',
                  original_raw_reward=0,original_complete_outputs_available=False,
                  corrected_original_actor_score=False,official_verifier_timeout_sec=task.config.verifier.timeout_sec,
                  SDK_and_model_proxies_unset=True)
    def save():TARGET.write_text(json.dumps(report,indent=2)+'\n')
    class Observed(SkillsBenchVerifierPythonArchiveEnvironment):
        async def _pull_image(self,image):
            report['phase']='native_archive_transport';save()
            await super()._pull_image(image)
            report['phase']='native_archive_ready';save()
        async def _configure_container_package_mirrors(self):
            report['phase']='original_container_package_setup';save()
            await super()._configure_container_package_mirrors()
            report['phase']='original_package_setup_ready';save()
    env=Observed(environment_dir=task.paths.environment_dir,environment_name='drone-verifier-interpreter-control',
                 session_id='drone-verifier-interpreter-control-20261012',trial_paths=paths,
                 task_env_config=task.config.environment,**cfg['environment']['kwargs'])
    save()
    try:
        async with asyncio.timeout(1800):await env.start(force_build=False)
        check=await env.exec('set -e; /usr/bin/python3.12 -c "import sys,numpy,scipy,yaml; print(sys.version); print(numpy.__version__,scipy.__version__,yaml.__version__)"; test -L /verifier && ! test -f /verifier/test_outputs.py && echo NATIVE_DEPS_AND_NO_EARLY_TESTS',timeout_sec=30)
        report['original_image_dependency_check']=dict(return_code=check.return_code,stdout=check.stdout,stderr=check.stderr)
        assert check.return_code==0 and 'NATIVE_DEPS_AND_NO_EARLY_TESTS' in check.stdout
        report['phase']='running_unchanged_original_official_test_script';save()
        async with asyncio.timeout(task.config.verifier.timeout_sec):
            verified=await Verifier(task=task,trial_paths=paths,environment=env).verify()
        text=paths.test_stdout_path.read_text(errors='replace')
        ctrf=json.loads((paths.verifier_dir/'ctrf.json').read_text())
        summary=ctrf['results']['summary']
        report.update(phase='completed',test_summary=summary,
                      native_control_verifier_result=verified.model_dump(mode='json'),
                      official_tests_collected=summary.get('tests',0)>0,
                      dependency_build_failure_absent='Failed to build' not in text,
                      official_stdout_path=str(paths.test_stdout_path),
                      original_test_bytes_preserved=all(p.read_bytes()==original_tests[p.name] for p in task.paths.tests_dir.iterdir() if p.is_file()))
        report['passed']=all(report[k] for k in ('official_tests_collected','dependency_build_failure_absent','original_test_bytes_preserved'))
        save()
    except Exception as error:
        report.update(phase='probe_failed',error_type=type(error).__name__);save();raise
    finally:
        try:await env.stop(delete=True)
        finally:report['ended_at']=datetime.now(timezone.utc).isoformat();save()
    print(json.dumps({k:v for k,v in report.items() if k!='original_image_dependency_check'}))


if __name__=='__main__':asyncio.run(main())
