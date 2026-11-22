"""Finish only missing JS runtime bytes using parallel filesystem transfers."""
import base64
import concurrent.futures
import json
import os
from pathlib import Path
import shlex
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
for key in ['http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','all_proxy','ALL_PROXY']:
    os.environ.pop(key,None)
from agentbay import AgentBay
from loguru import logger
logger.remove();logger.disable('agentbay')
from scripts.queue_skills_tuning_round416 import read,write
RUN=ROOT/'artifacts/skills_throughput_round467_20261101'
ARCHIVE=ROOT/'artifacts/skillsbench_official_round312_20261019/official_agent_runtime_round320.tar.gz'
KEYS=read(Path('/cpfs01/pnx/.codex_lhy/agentbay_key_pool_round395.json'))['keys']


def one(target):
    sid=target['session'];row=dict(target,at=time.time())
    try:
        owner=read(ROOT/'artifacts/agentbay_key_pool_round395/owners'/(sid+'.json'))['key_id']
        session=AgentBay(api_key=next(k for k in KEYS if k.endswith(owner))).get(sid).session
        def command(text,timeout=30):
            r=session.command.run(text,timeout_ms=timeout*1000)
            if not r.success or r.exit_code!=0:raise RuntimeError((r.stderr or r.stdout or 'command failed')[-350:])
            return r.stdout or ''
        state=command('test -x /opt/benchflow/bin/claude-agent-acp && echo JS_READY || echo JS_MISSING')
        if 'JS_READY' in state:return dict(row,already_ready=True)
        size=ARCHIVE.stat().st_size
        remote='/tmp/official-agent-runtime-round320.tar.gz'
        existing=int(command('stat -c %s '+remote+' 2>/dev/null || echo 0').strip())
        if existing!=size:
            offset=int(command('stat -c %s '+remote+'.runtime-part 2>/dev/null || echo 0').strip())
            offset=min(offset,size)
            chunks=[(i,start,min(1024*1024,size-start)) for i,start in enumerate(range(offset,size,1024*1024))]
            started=time.time()
            def upload_chunk(item):
                index,start,length=item
                with ARCHIVE.open('rb') as source:
                    source.seek(start);data=source.read(length)
                result=session.file_system.write_file(f'/tmp/fast-js467-{index}.b64',base64.b64encode(data).decode('ascii'))
                if not result.success:raise RuntimeError('Runtime chunk upload failed')
                return length
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                transferred=sum(pool.map(upload_chunk,chunks))
            merge=f'''import base64,os,shutil
from pathlib import Path
dst=Path({remote!r});partial=Path({(remote+'.runtime-part')!r});temp=Path({(remote+'.fast467')!r})
if not dst.exists() or dst.stat().st_size!={size}:
 with temp.open('wb') as out:
  if {offset}:
   source=partial if partial.exists() else dst
   with source.open('rb') as inp:
    remaining={offset}
    while remaining:
     block=inp.read(min(1048576,remaining))
     if not block:raise RuntimeError('Incomplete existing runtime prefix')
     out.write(block);remaining-=len(block)
  for i in range({len(chunks)}):
   p=Path('/tmp/fast-js467-'+str(i)+'.b64');out.write(base64.b64decode(p.read_text()))
 if temp.stat().st_size!={size}:raise RuntimeError('Incomplete runtime archive')
 os.replace(temp,dst)
for i in range({len(chunks)}):Path('/tmp/fast-js467-'+str(i)+'.b64').unlink(missing_ok=True)
'''
            result=session.file_system.write_file('/tmp/merge-js467.py',merge)
            if not result.success:raise RuntimeError('Cannot write runtime merge operation')
            command('python3 /tmp/merge-js467.py',60)
            row.update(transferred_bytes=transferred,transfer_seconds=time.time()-started,
                       bytes_per_second=transferred/(time.time()-started),preserved_prefix_bytes=offset)
        # The archive is byte-for-byte assembled from the unchanged official
        # cache. Existing benchmark actors never enter this installing-only path.
        if 'JS_READY' not in command('test -x /opt/benchflow/bin/claude-agent-acp && echo JS_READY || true'):
            command('sudo tar -xzf '+remote+' -C /; test -x /opt/benchflow/bin/claude-agent-acp',90)
            # End just the obsolete archive download, so its normal infrastructure
            # retry observes the now-complete file and continues relay setup.
            command("pkill -f '^curl .*skillsbench-runtime.local/official_agent_runtime_round320.tar.gz' || true")
        return dict(row,ready=True)
    except Exception as e:return dict(row,error=str(e)[:450])


def main():
    RUN.mkdir(parents=True,exist_ok=True);completed=set();attempts={}
    while True:
        targets={};all_done=True
        for name in ['skills_static_replay_round462_20261101','skills_static_full_round463_20261101']:
            for job in read(ROOT/'artifacts'/name/'registration.json')['jobs']:
                if job['seed']!=333:continue
                rows=read(Path(job['folder'])/'manifest.json').get('rows',[])
                all_done &= sum(bool(r.get('valid')) for r in rows)>=job['planned']
                for w in read(Path(job['folder'])/'retry_controller_round315.json').get('workers',{}).values():
                    sid=w.get('session_id')
                    if sid and w.get('phase')=='installing' and sid not in completed and attempts.get(sid,0)<2:
                        targets[sid]=dict(session=sid,job=job['id'])
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            futures={pool.submit(one,t):sid for sid,t in targets.items()}
            for f in concurrent.futures.as_completed(futures):
                row=f.result();sid=row['session'];attempts[sid]=attempts.get(sid,0)+1
                if row.get('ready') or row.get('already_ready'):completed.add(sid)
                with (RUN/'transfer_events.jsonl').open('a') as h:h.write(json.dumps(row)+'\n')
                write(RUN/'transfer_status.json',dict(at=time.time(),ready=len(completed),attempts=attempts,last=row))
        if all_done:break
        time.sleep(30)


if __name__=='__main__':main()
