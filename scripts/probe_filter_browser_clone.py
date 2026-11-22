"""Browser positive control in an isolated container; no benchmark solution."""
import json
from pathlib import Path
import re
import shlex
import uuid
from datetime import datetime, timezone

from loguru import logger
logger.remove()
from agentbay import AgentBay
logger.remove()
logger.disable('agentbay')

ROOT=Path('/cpfs01/pnx/power_agent')
PROGRAM='''
import json, traceback, selenium
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.chrome.service import Service
rows=[]
for explicit in [False, True]:
    driver=None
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
        rows.append(dict(explicit_driver=explicit,selenium=selenium.__version__,value=value,passed=value==2))
    except Exception as error:
        rows.append(dict(explicit_driver=explicit,selenium=selenium.__version__,passed=False,error=traceback.format_exc()))
    finally:
        if driver:driver.quit()
print(json.dumps(rows))
'''


def main():
    audit=json.loads((ROOT/'artifacts/filter_browser_environment_audit_20261011.json').read_text())
    row=next(r for r in audit['rows'] if r.get('checks'))
    log=list(Path(row['job']).glob('*/trial.log'))[-1].read_text()
    session_id=re.search(r'\[agentbay\] session=(\S+)',log).group(1)
    lookup=AgentBay().get(session_id)
    if not lookup.success:raise RuntimeError('Source VM released before browser probe')
    session=lookup.session;session.link_url='';session.token=''
    def run(command,timeout_ms=60000):
        response=session.command.execute_command(command,timeout_ms=timeout_ms)
        return dict(success=response.success,output=response.output)
    image='alexgshaw/filter-js-from-html:20251031'
    name='browser-positive-control-'+uuid.uuid4().hex[:12]
    create=run('sudo docker run --pull=never -d --name '+shlex.quote(name)+' --entrypoint /bin/sh '+shlex.quote(image)+' -c "sleep 600"')
    if not create['success']:raise RuntimeError('Could not launch isolated browser probe')
    outputs=[]
    try:
        for version in ['system','4.38.0']:
            command='python -c '+shlex.quote(PROGRAM)
            if version!='system':
                command='. /root/.local/bin/env; /root/.local/bin/uv run --no-project --python 3.13 --with selenium==4.38.0 '+command
            output=run('sudo docker exec '+shlex.quote(name)+' sh -c '+shlex.quote(command))
            outputs.append(dict(requested_version=version,**output))
            print(json.dumps(outputs[-1]),flush=True)
    finally:
        cleanup=run('sudo docker rm -f '+shlex.quote(name))
    report=dict(at=datetime.now(timezone.utc).isoformat(),isolated_container=True,
        benchmark_reward_claim=False,online_actor_modified=False,outputs=outputs,cleanup=cleanup)
    (ROOT/'artifacts/filter_browser_clone_probe_20261011.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
