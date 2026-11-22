"""Resume interrupted harness downloads on static-replay VMs before actors run."""
import concurrent.futures
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
for key in ['http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','all_proxy','ALL_PROXY']:
    os.environ.pop(key,None)
from loguru import logger
logger.remove();logger.disable('agentbay')
from agentbay import AgentBay
from scripts.queue_skills_tuning_round416 import read,write
RUN=ROOT/'artifacts/skills_static_full_round463_20261101'
KEYS=read(Path('/cpfs01/pnx/.codex_lhy/agentbay_key_pool_round395.json'))['keys']
SHELL='''set -eu
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
exec 9>/tmp/static-runtime-repair464.lock
flock -n 9 || exit 0
test ! -f /tmp/skillsbench-official/ready || exit 0
cd /tmp/skillsbench-official
curl -fSL -C - --retry 3 --retry-delay 2 --connect-timeout 10 --max-time 1800 --proxy http://127.0.0.1:18831 http://skillsbench-runtime.local/benchflow-env-round461.tar.gz -o /tmp/benchflow-env-round461.tar.gz
tar -xzf /tmp/benchflow-env-round461.tar.gz -C /tmp/skillsbench-official
if test -f env/bin/bench-original425; then cp env/bin/bench-original425 env/bin/bench; fi
env/bin/python -c 'import importlib.metadata; assert importlib.metadata.version("benchflow")=="0.6.3"'
env/bin/bench --help >/tmp/benchflow-cache-validation464.log
touch ready
echo VERIFIED_RUNTIME_READY
'''


def repair(target):
    sid=target['session'];owner=ROOT/'artifacts/agentbay_key_pool_round395/owners'/(sid+'.json')
    try:
        key_id=read(owner)['key_id']
        session=AgentBay(api_key=next(k for k in KEYS if k.endswith(key_id))).get(sid).session
        result=session.command.run('test -f /tmp/skillsbench-official/ready && echo READY || echo NOT_READY',timeout_ms=20000)
        if (result.stdout or '').strip()=='READY':return dict(target,ready=True)
        result=session.command.run("pgrep -f '^bash /tmp/static-runtime-repair464.sh' >/dev/null && echo REPAIR_RUNNING || true",timeout_ms=20000)
        if 'REPAIR_RUNNING' in (result.stdout or ''):return dict(target,ready=False,repair_running=True)
        # Only installing workers enter this function. Stop an obsolete setup
        # shell before resuming its partial archive; no official actor is running.
        session.command.run("pkill -f '^bash /tmp/skillsbench-official-setup.sh' || true",timeout_ms=20000)
        session.command.run("pkill -f '^curl .*skillsbench-runtime.local/benchflow-env-round461.tar.gz' || true",timeout_ms=20000)
        session.file_system.write_file('/tmp/static-runtime-repair464.sh',SHELL)
        result=session.command.run('nohup bash /tmp/static-runtime-repair464.sh >/tmp/static-runtime-repair464.log 2>&1 < /dev/null & echo REPAIR_STARTED',timeout_ms=20000)
        return dict(target,ready=False,repair_started='REPAIR_STARTED' in (result.stdout or ''))
    except Exception as e:
        return dict(target,ready=False,error=str(e)[:400])


def main():
    launched={}
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        while True:
            targets={}
            for name in ['skills_static_replay_round462_20261101','skills_static_full_round463_20261101']:
                for job in read(ROOT/'artifacts'/name/'registration.json')['jobs']:
                    if job['seed']!=333:continue
                    p=Path(job['folder'])/'retry_controller_round315.json'
                    for w in read(p).get('workers',{}).values():
                        sid=w.get('session_id')
                        if sid and w.get('phase')=='installing' and time.time()-launched.get(sid,0)>600:
                            targets[sid]=dict(session=sid,job=job['id'])
            for result in pool.map(repair,targets.values()):
                launched[result['session']]=time.time()
                with (RUN/'runtime_repair_events464.jsonl').open('a') as f:
                    f.write(json.dumps(dict(at=time.time(),**result))+'\n')
            write(RUN/'runtime_repair_status464.json',dict(at=time.time(),sessions=len(launched)))
            time.sleep(30)


if __name__=='__main__':main()
