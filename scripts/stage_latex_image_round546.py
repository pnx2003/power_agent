"""Stage the existing original task image through bounded SDK file parts."""
import concurrent.futures,json,os,shlex,sys,time,threading
from pathlib import Path
R=Path('/cpfs01/pnx/power_agent');sys.path.insert(0,str(R));D=R/'artifacts/environment_repair_round546_20261107';D.mkdir(exist_ok=True)
ARCHIVE=R/'artifacts/qwen36_finish_repair_round526_20261106/task-env-latex-formula-extraction526.tar.gz';IMAGE='local/skillsbench-prepared425-latex-formula-extraction:latest'
SESSIONS=['s-04pomiluouokzyz1j','s-04pomkj51y5ujuuon']
def write(name,data):
 p=D/name;t=p.with_suffix('.tmp');t.write_text(json.dumps(dict(at=time.time(),**data),indent=2));t.replace(p)
def main():
 for k in list(os.environ):
  if k.lower() in ('http_proxy','https_proxy','all_proxy'):os.environ.pop(k)
 os.environ['AGENTBAY_LOG_LEVEL']='CRITICAL'
 from power_agent.agentbay_key_pool_round395 import install,PRIVATE
 install()
 from agentbay import AgentBay
 from loguru import logger
 logger.remove();key=json.loads(PRIVATE.read_text())['keys'][0]
 pieces=D/'latex-parts';pieces.mkdir(exist_ok=True);parts=[];size=512*1024*1024
 write('latex_transfer.json',dict(phase='splitting_original_archive',bytes=ARCHIVE.stat().st_size))
 with ARCHIVE.open('rb') as stream:
  i=0
  while block:=stream.read(size):
   part=pieces/f'part_{i:02d}.bin'
   if not part.exists() or part.stat().st_size!=len(block):part.write_bytes(block)
   parts.append(part);i+=1
 def stage(sid):
  s=AgentBay(api_key=key).get(sid).session
  def command(text,timeout=30):
   x=s.command.run(text,timeout_ms=timeout*1000)
   if not x.success or getattr(x,'exit_code',0):raise RuntimeError('VM staging command failed')
   return x.output
  if 'READY' in command('sudo docker image inspect '+IMAGE+' >/dev/null 2>&1 && echo READY || true'):
   write(sid+'.json',dict(phase='image_ready',reused=True));return
  remote='/tmp/latex-image546';command('mkdir -p '+remote)
  marker=D/(sid+'.marker');marker.write_text('original task image staging\n')
  initialized=s.file_system.upload_file(local_path=str(marker),remote_path=remote+'/ready-marker',wait_timeout=120)
  if not initialized.success:raise RuntimeError('SDK image staging initialization failed')
  completed=set();status_lock=threading.Lock()
  def upload(item):
   i,p=item
   target=remote+'/'+p.name
   existing=command('test -f '+target+' && stat -c %s '+target+' || echo 0').strip()
   if existing!=str(p.stat().st_size):
    result=s.file_system.upload_file(local_path=str(p),remote_path=target,wait_timeout=900)
    if not result.success:raise RuntimeError('SDK image part upload did not finish')
   with status_lock:
    completed.add(i)
    write(sid+'.json',dict(phase='uploading_original_image',completed_parts=len(completed),parts=len(parts),parallel_transfers=3))
  with concurrent.futures.ThreadPoolExecutor(max_workers=3) as uploads:
   list(uploads.map(upload,enumerate(parts)))
  shell='cat '+remote+'/part_*.bin | sudo docker load >'+remote+'/load.log 2>&1; echo $? >'+remote+'/load.rc'
  script=remote+'/load.sh';s.file_system.write_file(script,'#!/bin/bash\nset -o pipefail\n'+shell+'\n')
  command('nohup bash '+script+' >'+remote+'/driver.log 2>&1 </dev/null &')
  write(sid+'.json',dict(phase='loading_original_image'))
  for _ in range(120):
   if 'READY' in command('sudo docker image inspect '+IMAGE+' >/dev/null 2>&1 && echo READY || true'):
    # Only retire the obsolete image-import curl after the image is present.
    code="import pathlib,os,signal; needle=b'task-env-latex-formula-extraction526.tar.gz'; own=os.getpid(); pids=[]\nfor p in pathlib.Path('/proc').glob('[0-9]*/cmdline'):\n try:\n  args=p.read_bytes().split(b'\\0'); pid=int(p.parent.name)\n  if pid!=own and args and pathlib.Path(args[0].decode(errors='replace')).name=='curl' and any(needle in a for a in args):pids.append(pid)\n except (OSError,ValueError):pass\nfor pid in pids:\n try:os.kill(pid,signal.SIGTERM)\n except ProcessLookupError:pass\nprint(len(pids))"
    command('sudo python3 -c '+shlex.quote(code));write(sid+'.json',dict(phase='image_ready',original_archive_bytes=ARCHIVE.stat().st_size,retired_old_stream=True))
    return
   time.sleep(5)
  raise RuntimeError('Image load did not finish within10minutes')
 with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
  list(pool.map(stage,SESSIONS))
 write('latex_transfer.json',dict(phase='ready',sessions=SESSIONS,original_image=True))
if __name__=='__main__':main()
