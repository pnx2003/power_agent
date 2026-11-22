"""Bounded public blob reads plus sanitized pull errors on two live VMs."""
import concurrent.futures
from datetime import datetime,timezone
import json
from pathlib import Path
import re
import shlex

from scripts.diagnose_live_skills_pulls import AgentBay,ROOT,alive
from scripts.diagnose_skills_blob_transport import REMOTE
from scripts.diagnose_skills_pull_payloads import clean

PAYLOAD=REMOTE.replace('timeout=15','timeout=10').replace('bytes=0-65535','bytes=1048576-1572863').replace('data=response.read(65536);out.update(blob_http_status=response.status,sample_bytes=len(data),sample_seconds=time.monotonic()-started)',
    "out.update(blob_http_status=response.status,content_range=response.headers.get('Content-Range')); total=0; chunks=0\n while total<524288:\n  data=response.read(min(65536,524288-total))\n  if not data:break\n  total+=len(data);chunks+=1;out.update(sample_bytes=total,chunks=chunks,sample_seconds=time.monotonic()-started)")


def inspect(cell):
    ids=re.findall(r'\[agentbay\] session=(\S+)',Path(cell['log']).read_text(errors='replace'))
    lookup=AgentBay().get(ids[-1]);out=dict(task=cell['task'],vm_lookup_success=bool(lookup.success))
    if not lookup.success:return out
    session=lookup.session;session.link_url='';session.token=''
    source='TAG='+repr(cell['task']+'-v1.1')+'\n'+PAYLOAD
    result=session.command.execute_command('python3 -c '+shlex.quote(source),timeout_ms=60000)
    out['stream_command_success']=bool(result.success)
    if result.success:out['stream']=json.loads(result.output)
    command="sudo journalctl -u docker --no-pager -n 300 -o cat"
    diag=session.command.execute_command(command,timeout_ms=60000)
    out['daemon_command_success']=bool(diag.success)
    if diag.success:
        out['daemon_errors']=[clean(line)[:1500] for line in diag.output.splitlines()
            if any(w in line.lower() for w in ['retry','failed','timeout','error','reset','eof'])][-20:]
    return out


def main():
    m=json.loads((ROOT/'artifacts/v83_skillsbench_launch_20261011.json').read_text())
    cells=[c for c in m['cells'] if c['task'] in ['crystallographic-wyckoff-position-analysis','drone-planning-control'] and alive(c.get('pid'))]
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:rows=list(pool.map(inspect,cells))
    out=dict(at=datetime.now(timezone.utc).isoformat(),rows=rows,read_only=True,
        live_jobs_mutated=False,sample_bytes=524288,scope='Half-MiB non-prefix public blob range with chunk progress retained on timeout, plus sanitized Docker daemon errors. Not a full-image or root-cause proof.')
    (ROOT/'artifacts/skills_streaming_blob_diagnosis_20261011.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out),flush=True)


if __name__=='__main__':main()
