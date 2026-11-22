"""Read-only discovery of the exact fresh verifier-control container."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
import json
from pathlib import Path
import re
import shlex
from scripts.diagnose_live_skills_pulls import ROOT,AgentBay,alive


def main():
    known=set()
    for name in ['v83_skillsbench_launch_20261011.json','v83_long_reply_launch_20261011.json','research_expanded_boundary_launch_20261011.json']:
        manifest=json.loads((ROOT/'artifacts'/name).read_text())
        for c in manifest['cells']:
            if not alive(c.get('pid')):continue
            path=Path(c.get('log',''))
            if path.is_file():known.update(re.findall(r'\[agentbay\] session=(\S+)',path.read_text(errors='replace')))
    result=AgentBay().list(status='RUNNING',limit=100);assert result.success
    sessions=[r['sessionId'] if isinstance(r,dict) else r for r in result.session_ids]
    candidates=[sid for sid in sessions if sid not in known]
    container='harbor-original-skills-verifier-positive-control-20261011'
    def inspect(sid):
        lookup=AgentBay().get(sid)
        if not lookup.success:return None
        session=lookup.session;session.link_url='';session.token=''
        result=session.command.execute_command("sudo docker ps --filter name="+container+" --format '{{.Names}}'",timeout_ms=30000)
        if not result.success or container not in (result.output or '').splitlines():return None
        inner="ps -eo pid,etime,comm | tail -20; tail -20 /tmp/harbor-apt-update.log 2>/dev/null; tail -20 /tmp/harbor-apt-install.log 2>/dev/null; test -f /tmp/harbor-package-setup.ready && echo PACKAGE_READY"
        result=session.command.execute_command('sudo docker exec '+shlex.quote(container)+' sh -c '+shlex.quote(inner),timeout_ms=30000)
        return dict(native_control_container_confirmed=True,diagnostic_success=result.success,package_diagnostic=result.output)
    with ThreadPoolExecutor(max_workers=4) as pool:matches=[r for r in pool.map(inspect,candidates) if r is not None]
    out=dict(at=datetime.now(timezone.utc).isoformat(),read_only=True,live_jobs_mutated=False,candidate_sessions=len(candidates),matches=matches)
    (ROOT/'artifacts/skills_verifier_native_phase_diagnosis_20261011.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))


if __name__=='__main__':main()
