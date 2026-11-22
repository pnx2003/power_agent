"""Read-only browser prerequisite inspection of currently live HTML trials."""
import json
import os
from pathlib import Path
import re
import shlex
from datetime import datetime, timezone

from loguru import logger
logger.remove()
from agentbay import AgentBay
logger.remove()
logger.disable('agentbay')

ROOT = Path('/cpfs01/pnx/power_agent')


def inspect(cell):
    logs=list(Path(cell['job']).glob('*/trial.log'))
    if not logs:return dict(host=cell['host'],arm=cell['arm'],status='no_trial_log')
    content=logs[-1].read_text()
    match=re.search(r'\[agentbay\] session=(\S+)',content)
    if not match:return dict(host=cell['host'],arm=cell['arm'],status='session_not_created')
    lookup=AgentBay().get(match.group(1))
    if not lookup.success:return dict(host=cell['host'],arm=cell['arm'],status='session_released')
    session=lookup.session
    session.link_url='';session.token=''
    def run(command):
        result=session.command.execute_command(command,timeout_ms=20000)
        return result.output
    names=run('sudo docker ps --filter status=running --format "{{.Names}}"').split()
    checks=[]
    command=('command -v chromium; command -v chromium-browser; command -v chromedriver; '
             'chromium --version; chromedriver --version; '
             'python -c '+shlex.quote('import selenium; print("selenium_version="+selenium.__version__)')+'; '
             'printf "browser_driver_files="; ls -l /usr/bin/chromium /usr/bin/chromedriver')
    for name in names:
        if not name.startswith('harbor-'):continue
        state=run('sudo docker inspect --format "image={{.Config.Image}} paused={{.State.Paused}}" '+shlex.quote(name))
        if 'paused=true' in state:continue
        output=run('sudo docker exec '+shlex.quote(name)+' sh -c '+shlex.quote(command))
        checks.append(dict(container=name,image_state=state,read_only_browser_prerequisites=output))
    return dict(host=cell['host'],arm=cell['arm'],job=cell['job'],status='inspected',checks=checks)


def main():
    manifest=json.loads((ROOT/'artifacts/research_expanded_boundary_launch_20261011.json').read_text())
    rows=[]
    for cell in manifest['cells']:
        if cell['task']!='filter-js-from-html':continue
        p=Path('/proc')/str(cell.get('pid'))/'cmdline'
        if not p.exists() or b'scripts.run_tb21_v78_diagnostics' not in p.read_bytes():continue
        rows.append(inspect(cell))
    report=dict(at=datetime.now(timezone.utc).isoformat(),read_only=True,
        benchmark_reward_claim=False,rows=rows)
    path=ROOT/'artifacts/filter_browser_environment_audit_20261011.json'
    path.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report))


if __name__=='__main__':main()
