"""Can one live preparation VM reach our public-image cache over the private route?"""
from datetime import datetime,timezone
import json
from pathlib import Path
import re
import shlex

from scripts.diagnose_live_skills_pulls import ROOT,AgentBay,alive


def main():
    m=json.loads((ROOT/'artifacts/v83_skillsbench_launch_20261011.json').read_text())
    c=next(c for c in m['cells'] if c['task']=='crystallographic-wyckoff-position-analysis' and alive(c.get('pid')))
    ids=re.findall(r'\[agentbay\] session=(\S+)',Path(c['log']).read_text(errors='replace'))
    lookup=AgentBay().get(ids[-1]);out=dict(at=datetime.now(timezone.utc).isoformat(),vm_lookup_success=bool(lookup.success))
    if lookup.success:
        session=lookup.session;session.link_url='';session.token=''
        source='''import urllib.request,json,time
started=time.monotonic()
try:
 op=urllib.request.build_opener(urllib.request.ProxyHandler({}))
 r=op.open('http://109.22.116.225:18720/health',timeout=10);body=r.read(100)
 out=dict(status=r.status,expected_body=body==b'public image cache ready\\n',seconds=time.monotonic()-started)
except Exception as e:out=dict(error_type=type(e).__name__,seconds=time.monotonic()-started)
print(json.dumps(out))'''
        result=session.command.execute_command('python3 -c '+shlex.quote(source),timeout_ms=60000)
        out['command_success']=bool(result.success)
        if result.success:out['route']=json.loads(result.output)
    out.update(read_only=True,live_job_mutated=False)
    (ROOT/'artifacts/skills_local_cache_route_20261011.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out),flush=True)


if __name__=='__main__':main()
