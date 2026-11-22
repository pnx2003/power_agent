"""Read-only VM pull diagnostics; suppress SDK credentials and transport logs."""
import os
os.environ['AGENTBAY_LOG_LEVEL']='ERROR'
from loguru import logger
logger.remove()
from agentbay import AgentBay
logger.remove();logger.disable('agentbay')

import concurrent.futures
import json
from pathlib import Path
import re
from datetime import datetime,timezone
from scripts.run_tb21_v79_sampling import alive

ROOT=Path('/cpfs01/pnx/power_agent')


def inspect(cell):
    sessions=re.findall(r'\[agentbay\] session=(\S+)',Path(cell['log']).read_text(errors='replace'))
    session_id=sessions[-1]
    response=AgentBay().get(session_id)
    out=dict(task=cell['task'],job=cell['job'],vm_lookup_success=bool(response.success),read_only=True)
    if response.success:
        session=response.session;session.link_url='';session.token=''
        command="ps -eo pid,pcpu,pmem,comm --sort=-pcpu | head -12; df -h /; sudo docker images --format '{{.Repository}}:{{.Tag}} {{.Size}}'; curl -sS -o /dev/null --max-time 15 -w 'GHCR_CONTROL_HTTP=%{http_code} CONNECT=%{time_connect} TOTAL=%{time_total}\\n' https://ghcr.io/v2/"
        result=session.command.execute_command(command,timeout_ms=60000)
        out['diagnostic']=dict(success=bool(result.success),output=result.output)
    return out


def main():
    m=json.loads((ROOT/'artifacts/v83_skillsbench_launch_20261011.json').read_text())
    cells=[c for c in m['cells'] if alive(c.get('pid'))]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:rows=list(pool.map(inspect,cells))
    out=dict(at=datetime.now(timezone.utc).isoformat(),rows=rows,mutated_live_jobs=False,
        scope='Read-only current VM status; an observation timeout is not evidence of a terminal job.')
    path=ROOT/'artifacts/skills_live_pull_diagnosis_20261011.json'
    path.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))


if __name__=='__main__':main()
