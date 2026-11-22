"""Read-only exact VM/container DNS and bridge evidence during Skills preparation."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
import json
from pathlib import Path
import re
import shlex
from scripts.diagnose_live_skills_pulls import ROOT,AgentBay,alive

PUBLIC_FETCH='''import time, urllib.request, socket
print("PYTHON_MIRROR_ADDRESSES", sorted(set(str(x[4][0]) for x in socket.getaddrinfo("mirrors.aliyun.com",80))))
for scheme in ("http", "https"):
    started=time.monotonic()
    try:
        with urllib.request.urlopen(scheme+"://mirrors.aliyun.com/ubuntu/dists/noble/InRelease",timeout=15) as response:
            content=response.read()
            print("PUBLIC_INDEX",scheme,"status",response.status,"bytes",len(content),"seconds",round(time.monotonic()-started,3))
    except Exception as error:
        print("PUBLIC_INDEX",scheme,"error",str(error),"seconds",round(time.monotonic()-started,3))
'''
INNER='; '.join([
    'echo CONTAINER_RESOLV; cat /etc/resolv.conf',
    'echo CONTAINER_ROUTE; cat /proc/net/route; cat /proc/net/ipv6_route | head -3',
    'echo MIRROR_DNS; timeout 10 getent ahostsv4 mirrors.aliyun.com; timeout 10 getent ahostsv6 mirrors.aliyun.com',
    'echo PACKAGE_PROCESS; ps -eo pid,ppid,etime,pcpu,stat,comm,args 2>/dev/null | awk \'$6=="apt-get" || $6=="http" || $6=="https" || $6=="gpgv" || $6=="store" || $6=="dpkg"\'',
    'echo UPDATE_LOG; tail -8 /tmp/harbor-apt-update.log; echo INSTALL_LOG; tail -12 /tmp/harbor-apt-install.log',
    'if test -f /tmp/harbor-package-setup.ready; then echo PACKAGE_SETUP_READY; else echo PACKAGE_SETUP_NOT_READY; fi',
    'PY=$(command -v python3 || command -v python); if test -n "$PY"; then "$PY" -c '+shlex.quote('exec('+repr(PUBLIC_FETCH)+')')+'; fi',
])

def inspect(cell):
    ids=re.findall(r'\[agentbay\] session=(\S+)',Path(cell['log']).read_text(errors='replace'))
    if not ids:return dict(task=cell['task'],no_session=True)
    response=AgentBay().get(ids[-1]);out=dict(task=cell['task'],host=cell['host'],pid=cell['pid'],vm_lookup_success=response.success)
    if not response.success:return out
    session=response.session;session.link_url='';session.token=''
    ps=session.command.execute_command("sudo docker ps --filter name=harbor- --format '{{.Names}}|{{.Status}}'",timeout_ms=30000)
    names=(ps.output or '').strip().splitlines();out['container_states']=names
    if len(names)!=1 or '(Paused)' in names[0]:
        out['skipped']='Actor branch or paused parent; no live actor mutation';return out
    name=shlex.quote(names[0].split('|',1)[0])
    command='echo VM_RESOLV; cat /etc/resolv.conf; echo VM_DNS; timeout 10 getent ahostsv4 mirrors.aliyun.com; echo DOCKER_BRIDGE; sudo docker inspect -f '+shlex.quote('{{.HostConfig.NetworkMode}} DNS={{json .HostConfig.Dns}} Networks={{json .NetworkSettings.Networks}}')+' '+name+'; sudo docker exec '+name+' sh -c '+shlex.quote(INNER)
    result=session.command.execute_command(command,timeout_ms=90000)
    out.update(success=result.success,dns_bridge_and_public_transport_evidence=result.output,read_only=True)
    return out

def main():
    manifest=json.loads((ROOT/'artifacts/v83_skillsbench_launch_20261011.json').read_text());selected=[]
    for cell in manifest['cells']:
        cfg=json.loads(Path(cell['config']).read_text())
        if not alive(cell.get('pid')) or 'SkillsBenchVerifierMappedArchiveEnvironment' not in cfg['environment']['import_path']:continue
        if list(Path(cell['job']).glob('*/agent/cumulative_mcmc_events.jsonl')):continue
        selected.append(cell)
    with ThreadPoolExecutor(max_workers=4) as pool:rows=list(pool.map(inspect,selected[:4]))
    out=dict(at=datetime.now(timezone.utc).isoformat(),rows=rows,live_jobs_mutated=False,scope='Actual current VM and task-container resolv/DNS/default Docker bridge, current apt logs, and small same-endpoint HTTP/HTTPS fetches. No DNS, network policy, apt configuration or live process changed.')
    (ROOT/'artifacts/skills_container_dns_diagnosis_20261011.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))

if __name__=='__main__':main()
