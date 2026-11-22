"""Preserve interrupted trials and fix proxy bypass for internal model traffic."""
import concurrent.futures
import json
import os
from pathlib import Path
import shlex
import sys

ROOT=Path('/cpfs01/pnx/power_agent');sys.path.insert(0,str(ROOT))
D=ROOT/'artifacts/skillsbench_official_round312_20261019'
os.environ['SKILLSBENCH_RUN_DIR']=str(D);os.environ['SKILLSBENCH_CONCURRENCY_PER_ARM']='12'
from scripts import run_skillsbench_official_round310 as base
STATE=json.loads((D/'retry_controller_round315.json').read_text())
CACHE_MOUNT_SCRIPT=r"""from pathlib import Path
p=Path('/tmp/skillsbench-official/env/lib/python3.13/site-packages/benchflow/sandbox/_compose_files/docker-compose-base.yaml')
text=p.read_text()
backup=p.with_suffix('.before-round318.yaml')
if not backup.exists():backup.write_text(text)
mount='      - /tmp/skillsbench-official/js-cache:/opt/benchflow\n'
if mount not in text:text=text.replace('    volumes:\n','    volumes:\n'+mount)
p.write_text(text)
"""

def repair(identifier,record):
    session=base.AgentBay().get(record['session_id']).session
    row=next((r for r in base.manifest['rows'] if r.get('worker')==identifier and r['phase']=='running'),None)
    cache="""sudo mkdir -p /tmp/skillsbench-official/js-cache
for cid in $(sudo docker ps -q); do
 if sudo docker exec "$cid" test -x /opt/benchflow/bin/claude-agent-acp; then
  sudo docker cp "$cid":/opt/benchflow/. /tmp/skillsbench-official/js-cache/
  break
 fi
done
"""
    base.command(session,cache,timeout=90)
    outcome=None
    if row:
        attempt=len(row.get('attempts',[]))+1
        local=D/'trials'/row['arm']/row['task']/f'attempt{attempt}'
        launched=json.loads((local/'launch.json').read_text())
        base.command(session,'sudo kill -TERM -- -'+launched['remote_pid']+' 2>/dev/null || true')
        remote=f'/tmp/skillsbench-official/jobs/round315-{row["arm"]}-{row["task"]}-a{attempt}'
        shell=f'mkdir -p {remote}; test ! -f {remote}.log || cp {remote}.log {remote}/runner.log; tar -czf {remote}.tar.gz -C {remote} .; chmod 644 {remote}.tar.gz'
        base.command(session,'sudo sh -c '+shlex.quote(shell),timeout=90)
        transfer=session.file_system.download_file(remote_path=remote+'.tar.gz',local_path=str(local/'artifacts.tar.gz'))
        if not transfer.success:raise RuntimeError('Interrupted trial collection failed: '+identifier)
        base.extract_trial_archive(local)
        outcome=base.collect_trial_outcome(local,row['task'],'restarted_for_local_proxy_bypass')
        if not outcome['valid']:outcome.update(error='Infrastructure restart: internal model traffic was sent through the download proxy')
        base.save(str(local.relative_to(D)/'interrupted_round318.json'),dict(at=base.now(),**outcome))
    base.command(session,'sudo docker ps -aq | xargs -r sudo docker rm -f >/dev/null',timeout=90)
    conf=dict(proxies=dict(default=dict(httpProxy='http://172.17.0.1:18831',httpsProxy='http://172.17.0.1:18831',noProxy=base.INTERNAL_NO_PROXY)))
    session.file_system.write_file('/tmp/skillsbench-docker-config.json',json.dumps(conf))
    base.command(session,'sudo cp /tmp/skillsbench-docker-config.json /root/.docker/config.json; sudo chmod 600 /root/.docker/config.json')
    session.file_system.write_file('/tmp/skillsbench-proxy-fix-round318.py',CACHE_MOUNT_SCRIPT)
    base.command(session,'sudo python3 /tmp/skillsbench-proxy-fix-round318.py')
    return dict(worker=identifier,task=row['task'] if row else None,arm=row['arm'] if row else None,outcome=outcome)

def main():
    results=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        futures=[pool.submit(repair,name,record) for name,record in STATE['workers'].items()]
        for future in concurrent.futures.as_completed(futures):
            result=future.result();results.append(result)
            base.save('proxy_repair_round318.json',dict(at=base.now(),phase='repairing',repaired=len(results),workers=results))
    by_task={(r['arm'],r['task']):r for r in results if r['task']}
    for row in base.manifest['rows']:
        if row.get('retry_round')!='round315' or row.get('valid'):continue
        repaired=by_task.get((row['arm'],row['task']))
        if repaired:
            outcome=repaired['outcome'];row.setdefault('attempts',[]).append(outcome)
            if outcome['valid']:
                row.update(phase='terminal',**outcome);continue
        row.update(phase='queued',valid=False,reward=None,error=None,attempt_limit=len(row.get('attempts',[]))+2,
            infrastructure_fix='round318: explicit internal gateway proxy bypass')
    base.update()
    base.save('proxy_repair_round318.json',dict(at=base.now(),phase='repaired',repaired=len(results),workers=results))
    print('Repaired workers:',len(results),flush=True)

if __name__=='__main__':main()
