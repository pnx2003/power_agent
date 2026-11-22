"""Independent original-image browser smoke test with bounded positive controls."""
import asyncio
import json
from pathlib import Path
import shlex
from datetime import datetime, timezone

from loguru import logger
from harbor.models.task.task import Task
from harbor.models.trial.paths import TrialPaths
from power_agent.rotating_mirror_environment import RefillAgentBayEnvironment
logger.remove()
logger.disable('agentbay')

ROOT=Path('/cpfs01/pnx/power_agent')
PROGRAM='''
import json, sys, signal, traceback, selenium
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.chrome.service import Service
explicit=sys.argv[1]=='explicit'
driver=None
def expired(*args):raise TimeoutError('Positive-control browser startup exceeded 20 seconds')
signal.signal(signal.SIGALRM,expired);signal.alarm(20)
options=Options()
for option in ['--headless','--no-sandbox','--disable-dev-shm-usage','--disable-gpu']:
    options.add_argument(option)
try:
    if explicit:
        options.binary_location='/usr/bin/chromium'
        driver=webdriver.Chrome(service=Service('/usr/bin/chromedriver'),options=options)
    else:
        driver=webdriver.Chrome(options=options)
    driver.get('data:text/html,<html><body><script>window.browser_probe=2</script></body></html>')
    value=driver.execute_script('return window.browser_probe')
    print(json.dumps(dict(explicit_driver=explicit,selenium=selenium.__version__,value=value,passed=value==2)),flush=True)
except Exception:
    print(json.dumps(dict(explicit_driver=explicit,selenium=selenium.__version__,passed=False,error=traceback.format_exc())),flush=True)
finally:
    if driver:driver.quit()
    signal.alarm(0)
'''


async def main(driver_env=False):
    manifest=json.loads((ROOT/'artifacts/research_expanded_boundary_launch_20261011.json').read_text())
    template=next(c for c in manifest['cells'] if c['task']=='filter-js-from-html')
    cfg=json.loads(Path(template['config']).read_text())
    task=Task(Path('/cpfs01/pnx/terminal-bench-2-1/tasks/filter-js-from-html'))
    tag='filter_browser_driver_env_probe_20261011' if driver_env else 'filter_browser_fresh_probe_20261011'
    directory=ROOT/'artifacts'/tag
    paths=TrialPaths(directory);paths.trial_dir.mkdir(parents=True,exist_ok=True)
    env=RefillAgentBayEnvironment(environment_dir=task.paths.environment_dir,
        environment_name='browser-positive-control',session_id='browser-positive-control-20261011',
        trial_paths=paths,task_env_config=task.config.environment,**cfg['environment']['kwargs'])
    report=dict(started_at=datetime.now(timezone.utc).isoformat(),
        benchmark_reward_claim=False,online_actor_modified=False,rows=[])
    report['explicit_driver_environment']=driver_env
    output=ROOT/'artifacts'/(tag+'.json')
    def save():output.write_text(json.dumps(report,indent=2)+'\n')
    save()
    try:
        report['phase']='preparing_original_image';save()
        await env.start(force_build=False)
        report['phase']='browser_positive_controls';save()
        for version in ['system','4.38.0']:
            for mode in (['default'] if driver_env else ['explicit','default']):
                command='python -c '+shlex.quote(PROGRAM)+' '+mode
                if version!='system':command='. /root/.local/bin/env; /root/.local/bin/uv run --no-project --python 3.13 --with selenium==4.38.0 '+command
                variables=dict(SE_CHROMEDRIVER='/usr/bin/chromedriver',SE_BROWSER_PATH='/usr/bin/chromium') if driver_env else None
                result=await env.exec(command,timeout_sec=90,env=variables)
                report['rows'].append(dict(version=version,mode=mode,return_code=result.return_code,
                    stdout=result.stdout,stderr=result.stderr))
                save();print(json.dumps(report['rows'][-1]),flush=True)
        report['phase']='completed'
    except Exception as error:
        report.update(phase='probe_error',error=f'{type(error).__name__}: {error}')
        raise
    finally:
        await env.stop(delete=True)
        report['ended_at']=datetime.now(timezone.utc).isoformat();save()


if __name__=='__main__':
    import sys
    asyncio.run(main(driver_env='--driver-env' in sys.argv))
