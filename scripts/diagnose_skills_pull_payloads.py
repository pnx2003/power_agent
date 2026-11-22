"""Read-only larger public blob samples and sanitized Docker errors."""
import concurrent.futures
from datetime import datetime,timezone
import json
from pathlib import Path
import re
import shlex

from scripts.diagnose_live_skills_pulls import AgentBay,ROOT,alive
from scripts.diagnose_skills_blob_transport import REMOTE

SAMPLE=20*1024*1024
PAYLOAD=REMOTE.replace('bytes=0-65535','bytes=1048576-22020095').replace('response.read(65536)',f'response.read({SAMPLE})').replace('timeout=15','timeout=60')


def clean(text):
    text=re.sub(r'https?://[^\s"\']+','<URL>',text)
    return re.sub(r'sha256:[a-fA-F0-9]+','<digest>',text)


def inspect(cell):
    ids=re.findall(r'\[agentbay\] session=(\S+)',Path(cell['log']).read_text(errors='replace'))
    lookup=AgentBay().get(ids[-1]);out=dict(task=cell['task'],vm_lookup_success=bool(lookup.success))
    if not lookup.success:return out
    session=lookup.session;session.link_url='';session.token=''
    source='TAG='+repr(cell['task']+'-v1.1')+'\n'+PAYLOAD
    blob=session.command.execute_command('python3 -c '+shlex.quote(source),timeout_ms=180000)
    out['sample_command_success']=bool(blob.success)
    if blob.success:out['transport']=json.loads(blob.output)
    cmd="sudo docker info --format '{{.Driver}} {{.DockerRootDir}}'; sudo du -sh /var/lib/docker; sudo journalctl -u docker --no-pager -n 60 -o cat"
    diag=session.command.execute_command(cmd,timeout_ms=60000)
    out['daemon_command_success']=bool(diag.success)
    if diag.success:
        lines=diag.output.splitlines()
        out['storage']=clean('\n'.join(lines[:2]))
        out['daemon_errors']=[clean(line)[:1200] for line in lines[2:]
            if any(word in line.lower() for word in ['error','warning','failed','timeout','retry','space','corrupt'])][-20:]
    return out


def main():
    m=json.loads((ROOT/'artifacts/v83_skillsbench_launch_20261011.json').read_text())
    cells=[c for c in m['cells'] if alive(c.get('pid')) and c['task'] in ['bike-rebalance','drone-planning-control']]
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:rows=list(pool.map(inspect,cells))
    out=dict(at=datetime.now(timezone.utc).isoformat(),rows=rows,sample_bytes=SAMPLE,
        read_only=True,live_jobs_mutated=False,
        scope='One20MiB public range per live preparation VM, plus sanitized daemon journal. A sample does not prove full image correctness or explain all stalls.')
    (ROOT/'artifacts/skills_pull_payload_diagnosis_20261011.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out),flush=True)


if __name__=='__main__':main()
