"""Read apt diagnostics on the failed SkillsBench VM if it is retained."""
import json
import os
from pathlib import Path
import re
import shlex
from datetime import datetime, timezone

os.environ['AGENTBAY_LOG_LEVEL']='ERROR'
from loguru import logger
logger.remove()
from agentbay import AgentBay
logger.remove();logger.disable('agentbay')

ROOT=Path('/cpfs01/pnx/power_agent')


def main():
    m=json.loads((ROOT/'artifacts/v83_skillsbench_launch_20261011.json').read_text())
    cell=next(c for c in m['cells'] if c['task']=='bike-rebalance')
    trial=next(Path(cell['job']).glob('bike-rebalance*'))
    log=(trial/'trial.log').read_text(errors='replace')
    session_id=re.search(r'\[agentbay\] session=(\S+)',log).group(1)
    lookup=AgentBay().get(session_id)
    out=dict(at=datetime.now(timezone.utc).isoformat(),task=cell['task'],job=cell['job'],
        vm_lookup_success=bool(lookup.success),read_only=True,benchmark_reward_claim=False)
    if lookup.success:
        session=lookup.session;session.link_url='';session.token=''
        result=session.command.execute_command("sudo docker ps -a --format '{{.Names}} {{.Image}}'",timeout_ms=60000)
        out['containers']=dict(success=result.success,output=result.output)
        names=[line.split()[0] for line in (result.output or '').splitlines() if 'skillsbench:bike-rebalance' in line]
        if names:
            command="cat /etc/os-release; cat /etc/apt/sources.list /etc/apt/sources.list.d/*.sources 2>/dev/null; apt-cache policy tmux asciinema; tail -50 /tmp/harbor-apt-update.log 2>/dev/null"
            result=session.command.execute_command('sudo docker exec '+shlex.quote(names[0])+' sh -c '+shlex.quote(command),timeout_ms=60000)
            out['apt']=dict(success=result.success,output=result.output)
    path=ROOT/'artifacts/skills_bike_package_source_diagnosis_20261011.json'
    path.write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out))


if __name__=='__main__':
    main()
