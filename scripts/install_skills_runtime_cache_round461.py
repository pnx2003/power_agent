"""Unblock new, pre-agent VM setup with a verified existing official harness env."""
import concurrent.futures
import json
import os
from pathlib import Path
import shlex
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
for k in ['http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','all_proxy','ALL_PROXY']:os.environ.pop(k,None)
RUN=ROOT/'artifacts/skills_mainline_scale_round461_20261101'
from agentbay import AgentBay
from loguru import logger
logger.remove();logger.disable('agentbay')
keys=json.loads(Path('/cpfs01/pnx/.codex_lhy/agentbay_key_pool_round395.json').read_text())['keys']

def command(session,text,timeout=60):
    result=session.command.run(text,timeout_ms=timeout*1000)
    if not result.success or result.exit_code!=0:raise RuntimeError((result.stderr or result.stdout or 'VM command failed')[-900:])
    return result.stdout or ''

def one(target):
    record=dict(session=target['session'],job=target['job'],at=time.time())
    try:
        owners=json.loads((RUN/'runtime_session_owners.json').read_text())['owners']
        record_file=ROOT/'artifacts/agentbay_key_pool_round395/owners'/(target['session']+'.json')
        key_id=json.loads(record_file.read_text())['key_id'] if record_file.exists() else owners[target['session']]
        key=next(k for k in keys if k.endswith(key_id))
        s=AgentBay(api_key=key).get(target['session']).session
        if command(s,'test -f /tmp/skillsbench-official/ready && echo READY || echo NOT_READY').strip()=='READY':return dict(record,ready=True,already_ready=True)
        # Reuse the existing resumable local asset transport, never context-sync
        # a large file or reinstall packages from an external index per worker.
        os.environ.setdefault('SKILLSBENCH_RUN_DIR',target['folder'])
        from scripts import run_skillsbench_official_round310 as base
        base.command=command
        os.environ['SKILLSBENCH_RUNTIME_ASSET_PROXY']='1'
        base.upload(s,RUN/'benchflow-env-round461.tar.gz','/tmp/benchflow-env-round461.tar.gz',asset_url='http://skillsbench-runtime.local/benchflow-env-round461.tar.gz')
        stop='''import os,signal,time
from pathlib import Path
if Path('/tmp/skillsbench-official/ready').exists():print('ALREADY_READY');raise SystemExit()
for p in Path('/proc').glob('[0-9]*/cmdline'):
 try:
  a=p.read_bytes().split(bytes([0]))
  setup=any(x==b'/tmp/skillsbench-official-setup.sh' for x in a) and Path(os.fsdecode(a[0])).name=='bash'
  install=Path(os.fsdecode(a[0])).name=='uv' and b'pip' in a and b'install' in a and b'benchflow==0.6.3' in a
  if setup or install:os.kill(int(p.parent.name),signal.SIGTERM)
 except (FileNotFoundError,ProcessLookupError):pass
time.sleep(1)
print('INSTALL_FROM_CACHE')
'''
        marker=command(s,'python3 -c '+shlex.quote(stop))
        if 'ALREADY_READY' in marker:return dict(record,ready=True,already_ready=True)
        shell='''set -eu
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
cd /tmp/skillsbench-official
if test -d env; then mv env env.incomplete-round461; fi
tar -xzf /tmp/benchflow-env-round461.tar.gz -C /tmp/skillsbench-official
if test -f env/bin/bench-original425; then cp env/bin/bench-original425 env/bin/bench; fi
env/bin/python -c 'import importlib.metadata; assert importlib.metadata.version("benchflow")=="0.6.3"'
env/bin/bench --help >/tmp/benchflow-cache-validation461.log
touch ready
echo VERIFIED_RUNTIME_READY
'''
        output=command(s,'bash -c '+shlex.quote(shell),180)
        return dict(record,ready='VERIFIED_RUNTIME_READY' in output,cache_installed=True)
    except Exception as e:return dict(record,ready=False,error=str(e)[:1000])

def main():
    reg=json.loads((RUN/'registration.json').read_text());index={j['id']:j for j in reg['jobs']};finished=set()
    with concurrent.futures.ThreadPoolExecutor(max_workers=24) as pool:
        while True:
            targets={}
            for p in (RUN/'nodes').glob('*/status.json'):
                for name in json.loads(p.read_text())['active']:
                    j=index[name];q=Path(j['folder'])/'retry_controller_round315.json'
                    if not q.exists():continue
                    for w in json.loads(q.read_text()).get('workers',{}).values():
                        if w.get('session_id') and w.get('phase')=='installing' and w['session_id'] not in finished:
                            targets[w['session_id']]=dict(session=w['session_id'],job=name,folder=j['folder'])
            if '--canary' in sys.argv:targets=dict(list(targets.items())[:1])
            rows=list(pool.map(one,targets.values()))
            for row in rows:
                if row.get('ready'):finished.add(row['session'])
                with (RUN/'runtime_cache_events.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
            (RUN/'runtime_cache_status.json').write_text(json.dumps(dict(at=time.time(),ready=len(finished),last_batch=rows),indent=2)+'\n')
            if '--canary' in sys.argv:return
            time.sleep(30)
if __name__=='__main__':main()
