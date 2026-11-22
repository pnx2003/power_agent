"""Refresh completed supplement cells without changing primary run selection."""
import json
import os
from pathlib import Path
import subprocess
import time

R=Path('/cpfs01/pnx/power_agent')
D=R/'artifacts/qwen35_paper_gaps_round579_20261112'
PY=R/'artifacts/clawarena_team_env_round305/bin/python'


def main():
    last=None;deadline=time.time()+72*3600
    environment={k:v for k,v in os.environ.items() if k.lower() not in ('http_proxy','https_proxy','all_proxy')}
    while time.time()<deadline:
        counts=[];done=True
        for lane in ['remote','local']:
            p=D/lane/'status.json'
            data=json.loads(p.read_text()) if p.exists() else {}
            counts.extend((x['id'],x['completed']) for x in data.get('jobs',[]))
            done=done and (D/lane/'terminal.json').exists()
        signature=tuple(counts)
        if signature!=last:
            with (D/'paper_refresh.log').open('ab') as log:
                result=subprocess.run([str(PY),str(R/'scripts/refresh_paper_round552.py')],cwd=R,env=environment,stdout=log,stderr=log)
            (D/'paper_refresh.json').write_text(json.dumps(dict(at=time.time(),returncode=result.returncode,counts=counts),indent=2))
            if result.returncode==0:last=signature
        if done:return
        time.sleep(900)


if __name__=='__main__':main()
