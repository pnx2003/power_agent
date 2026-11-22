"""Read-only package/network observations in exact live mapped Skills preparation VMs."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
import json
from pathlib import Path
import re
import shlex
from scripts.diagnose_live_skills_pulls import ROOT,AgentBay,alive

INNER=r'''cat /etc/os-release | head -6
ps -eo pid,ppid,etime,pcpu,stat,comm,args | sed -n '/apt-get\|\/apt\/methods\|gpgv\|dpkg/ p'
for pid in $(pgrep -x apt-get); do echo APT_WAIT_CHANNEL; cat /proc/$pid/wchan; done
apt-config dump | sed -n '/Acquire::.*Timeout\|Acquire::Retries\|ForceIPv/ p'
apt-config dump | awk '/Proxy/ {print $1, "CONFIGURED"}'
echo INSTALLED_REQUIRED_PACKAGES
dpkg-query -W -f='${Package} ${Version}\n' tmux asciinema curl ca-certificates 2>/dev/null || true
echo UPDATE_LOG
tail -30 /tmp/harbor-apt-update.log 2>/dev/null
echo INSTALL_LOG
tail -20 /tmp/harbor-apt-install.log 2>/dev/null
echo INDEX_BYTES
du -sh /var/lib/apt/lists
find /var/lib/apt/lists/partial -type f -printf '%f %s\n' | head -12
if test -f /tmp/harbor-package-setup.ready; then echo PACKAGE_SETUP_READY; else echo PACKAGE_SETUP_NOT_READY; fi
'''


def inspect(c):
    ids=re.findall(r'\[agentbay\] session=(\S+)',Path(c['log']).read_text(errors='replace'))
    if not ids:return dict(task=c['task'],no_session_log=True)
    response=AgentBay().get(ids[-1]);out=dict(task=c['task'],host=c['host'],pid=c['pid'],vm_lookup_success=response.success,read_only=True)
    if not response.success:return out
    session=response.session;session.link_url='';session.token=''
    ps=session.command.execute_command("sudo docker ps --filter name=harbor- --format '{{.Names}}|{{.Status}}'",timeout_ms=30000)
    names=(ps.output or '').strip().splitlines()
    out['container_states']=names
    if not ps.success or len(names)!=1 or '(Paused)' in names[0]:
        out['diagnostic_skipped']='Actor branch or paused parent; leave existing actor untouched';return out
    name=names[0].split('|',1)[0]
    check=session.command.execute_command('sudo docker exec '+shlex.quote(name)+' sh -c '+shlex.quote(INNER),timeout_ms=60000)
    out['package_diagnostic_success']=check.success;out['package_diagnostic']=check.output
    # Two small public index-control transfers; no task files or configuration changed.
    base='mirrors.aliyun.com/ubuntu/dists/noble/InRelease'
    command="curl -sS -o /dev/null --max-time 15 -w 'HTTP_STATUS=%{http_code} CONNECT=%{time_connect} TOTAL=%{time_total} BYTES=%{size_download}\\n' http://"+base+"; curl -sS -o /dev/null --max-time 15 -w 'HTTPS_STATUS=%{http_code} CONNECT=%{time_connect} TOTAL=%{time_total} BYTES=%{size_download}\\n' https://"+base
    check=session.command.execute_command(command,timeout_ms=45000)
    out['public_index_http_https_control_success']=check.success;out['public_index_http_https_control']=check.output
    return out


def main():
    m=json.loads((ROOT/'artifacts/v83_skillsbench_launch_20261011.json').read_text());selected=[]
    for c in m['cells']:
        cfg=json.loads(Path(c['config']).read_text())
        if not alive(c.get('pid')) or 'SkillsBenchVerifierMappedArchiveEnvironment' not in cfg['environment']['import_path']:continue
        if list(Path(c['job']).glob('*/agent/cumulative_mcmc_events.jsonl')):continue
        selected.append(c)
    # First four span original Ubuntu and Debian task images without changing them.
    selected=selected[:4]
    with ThreadPoolExecutor(max_workers=4) as pool:rows=list(pool.map(inspect,selected))
    out=dict(at=datetime.now(timezone.utc).isoformat(),read_only=True,live_jobs_mutated=False,rows=rows,scope='Actual package waits, installed versions, public mirror index controls. HTTP/HTTPS controls run in the same VM host; package diagnostics run in exact task container. No live process, apt source, package or actor setting was changed.')
    (ROOT/'artifacts/skills_cold_package_setup_diagnosis_20261011.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))


if __name__=='__main__':main()
