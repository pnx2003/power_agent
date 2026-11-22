"""Continue bounded retries of infrastructure failures after the current official wave."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import subprocess
import time
import sys

import httpx

ROOT=Path('/cpfs01/pnx/power_agent')
D=Path(os.environ.get('SKILLSBENCH_RUN_DIR',str(ROOT/'artifacts/skillsbench_official_round312_20261019')))
sys.path.insert(0,str(ROOT))
from power_agent.skillsbench_package_prefetch_round320 import prefetch_complete
ACTIVE=D/'repair_followthrough_active_round320.json'

def state(phase,**fields):
    path=D/'repair_followthrough_round320.json';temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(dict(at=time.time(),pid=os.getpid(),phase=phase,**fields),ensure_ascii=False,indent=2)+'\n')
    temporary.replace(path)

def prefetch(rows):
    urls=set()
    for row in rows:
        urls.update(re.findall(r'https?://(?:archive\.ubuntu\.com|security\.ubuntu\.com|files\.pythonhosted\.org)/[^\s\"\'\\]+?\.(?:deb|whl)',str(row.get('error') or '')))
    def fetch(url):
        try:
            return prefetch_complete(url,D/'download_cache_round320')
        except (httpx.HTTPError,OSError,subprocess.TimeoutExpired):return False
    with ThreadPoolExecutor(max_workers=4) as pool:ok=list(pool.map(fetch,sorted(urls)))
    return dict(requested=len(urls),cached=sum(ok))

def main():
    ACTIVE.write_text(json.dumps(dict(pid=os.getpid(),started_at=time.time()))+'\n')
    try:
        for wave in range(3):
            while True:
                controller=json.loads((D/'retry_controller_round315.json').read_text())
                if controller.get('phase')=='finished' and (D/'admission_finished_retry_round315.json').exists():break
                state('waiting_for_current_wave',additional_waves_started=wave)
                time.sleep(30)
            rows=json.loads((D/'manifest.json').read_text())['rows']
            failed=[r for r in rows if not r.get('valid') and r['phase']!='resource_blocked']
            if not failed:state('finished',remaining_invalid=0);return
            if wave==2:
                state('needs_attention',additional_waves_started=wave,
                    remaining=[dict(arm=r['arm'],task=r['task'],error=str(r.get('error'))[-800:]) for r in failed]);return
            state('prefetching_failed_downloads',additional_waves_started=wave,failed=len(failed))
            result=prefetch(failed)
            state('starting_retry_wave',additional_waves_started=wave+1,failed=len(failed),prefetch=result)
            with (D/'repair_monitor_round320.log').open('a') as log:
                child=subprocess.Popen([str(ROOT/'artifacts/clawarena_team_env_round305/bin/python'),'-u',
                    str(ROOT/'scripts/repair_skillsbench_failures_round320.py')],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            if child.wait(timeout=60)!=0:raise RuntimeError('Could not start the next infrastructure retry wave')
            time.sleep(2)
    finally:ACTIVE.unlink(missing_ok=True)

if __name__=='__main__':main()
