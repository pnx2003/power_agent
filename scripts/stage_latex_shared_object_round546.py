"""Share one original image upload across both task VMs."""
import concurrent.futures
import json
import os
from pathlib import Path
import shlex
import sys
import time

ROOT=Path('/cpfs01/pnx/power_agent');sys.path.insert(0,str(ROOT))
from scripts.stage_latex_image_round546 import D,IMAGE,SESSIONS,write

def main():
    for key in list(os.environ):
        if key.lower() in ('http_proxy','https_proxy','all_proxy'):os.environ.pop(key)
    os.environ['AGENTBAY_LOG_LEVEL']='CRITICAL'
    from power_agent.agentbay_key_pool_round395 import install,PRIVATE
    install()
    from agentbay import AgentBay
    from loguru import logger
    import httpx
    logger.remove()
    client=AgentBay(api_key=json.loads(PRIVATE.read_text())['keys'][0])
    sessions={sid:client.get(sid).session for sid in SESSIONS}
    transfer=sessions[SESSIONS[0]].file_system._ensure_file_transfer()
    if not transfer._ensure_context_id()[0]:raise RuntimeError('Image object context unavailable')
    parts=sorted((D/'latex-parts').glob('part_*.bin'))
    def command(session,text):
        result=session.command.run(text,timeout_ms=20000)
        if not result.success or getattr(result,'exit_code',0):raise RuntimeError('Image preparation command failed')
        return result.output
    for session in sessions.values():command(session,'mkdir -p /tmp/latex-image546')
    def stage(part):
        remote='/tmp/latex-image546/'+part.name
        try:
            get=transfer._context_svc.get_file_download_url(transfer._context_id,remote)
        except Exception as error:
            if 'WyDriveFile.NotExist' not in str(error):raise
            get=None
        ready=False
        if getattr(get,'success',False):
            with httpx.Client(trust_env=False,timeout=20) as http:
                with http.stream('GET',get.url,headers={'Range':'bytes=0-0'}) as response:
                    ready=(response.status_code==206 and response.headers.get('content-range','').endswith('/'+str(part.stat().st_size)))
        if not ready:
            put=transfer._context_svc.get_file_upload_url(transfer._context_id,remote)
            if not getattr(put,'success',False):raise RuntimeError('Image object upload unavailable')
            status,_,_=transfer._put_file_sync(put.url,str(part),60,True,None,None)
            if status not in (200,201,204):raise RuntimeError('Image object upload failed')
            get=transfer._context_svc.get_file_download_url(transfer._context_id,remote)
        if not getattr(get,'success',False):raise RuntimeError('Image object download unavailable')
        for sid,session in sessions.items():
            existing=command(session,'test -f '+remote+' && stat -c %s '+remote+' || echo 0').strip()
            if existing==str(part.stat().st_size):continue
            script=remote+'.download546.sh'
            body='#!/bin/bash\nunset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY\nset -e\ncurl --noproxy "*" -fLsS --retry 3 --max-time 900 -C - '+shlex.quote(get.url)+' -o '+remote+'.direct546\ntest "$(wc -c < '+remote+'.direct546)" -eq '+str(part.stat().st_size)+'\nmv '+remote+'.direct546 '+remote+'\n'
            response=session.file_system.write_file(script,body)
            if not response.success:raise RuntimeError('Image download launch script unavailable')
            command(session,'chmod 600 '+script+'; nohup bash '+script+' >'+remote+'.download546.log 2>&1 </dev/null &')
        write('shared-'+part.name+'.json',dict(phase='original_object_shared',bytes=part.stat().st_size,sessions=len(sessions)))
    write('latex_transfer.json',dict(phase='uploading_shared_original_image',parts=len(parts),sessions=SESSIONS))
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:list(pool.map(stage,parts))
    loading=set();ready=set()
    for _ in range(180):
        for sid,session in sessions.items():
            if sid in ready:continue
            output=command(session,'sudo docker image inspect '+IMAGE+' >/dev/null 2>&1 && echo IMAGE_READY || true')
            if 'IMAGE_READY' in output:
                # Retire only this task's obsolete streaming import.
                code="from pathlib import Path;import os,signal\nfor p in Path('/proc').glob('[0-9]*/cmdline'):\n try:\n  a=p.read_bytes().split(b'\\0')\n  if a and Path(a[0].decode(errors='replace')).name=='curl' and any(b'task-env-latex-formula-extraction526.tar.gz' in x for x in a):os.kill(int(p.parent.name),signal.SIGTERM)\n except (OSError,ValueError):pass"
                command(session,'sudo python3 -c '+shlex.quote(code))
                ready.add(sid);write(sid+'.json',dict(phase='image_ready',shared_original_object=True));continue
            expected={p.name:p.stat().st_size for p in parts}
            check="from pathlib import Path;p=Path('/tmp/latex-image546');expected="+repr(expected)+";print(sum((p/n).exists() and (p/n).stat().st_size==size for n,size in expected.items()))"
            count=command(session,'python3 -c '+shlex.quote(check)).strip()
            write(sid+'.json',dict(phase='loading_original_image' if sid in loading else 'downloading_shared_image',completed_parts=int(count),parts=len(parts)))
            if int(count)==len(parts) and sid not in loading:
                command(session,'nohup bash -o pipefail -c '+shlex.quote('cat /tmp/latex-image546/part_*.bin | sudo docker load > /tmp/latex-image546/load.log 2>&1')+' >/tmp/latex-image546/driver.log 2>&1 </dev/null &')
                loading.add(sid)
        if len(ready)==len(sessions):
            write('latex_transfer.json',dict(phase='ready',sessions=SESSIONS,original_image=True,shared_object=True));return
        time.sleep(5)
    raise RuntimeError('Original image preparation is still incomplete')

if __name__=='__main__':main()
