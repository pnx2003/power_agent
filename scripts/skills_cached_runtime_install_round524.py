"""Worker-side: install the cached evaluation environment before any agent runs."""
import fcntl,json,os,signal,subprocess,time
from pathlib import Path
for key in list(os.environ):
 if key.lower() in ('http_proxy','https_proxy','all_proxy'):os.environ.pop(key)
ROOT=Path('/tmp/skillsbench-official');ROOT.mkdir(exist_ok=True)
def main():
 with (ROOT/'cached-runtime524.lock').open('a') as lock:
  try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  except BlockingIOError:return
  if (ROOT/'ready').exists():return
  archive=ROOT/'benchflow-env524.tar.gz'
  subprocess.run(['curl','--fail','--silent','--show-error','--location','--retry','3','--continue-at','-','--connect-timeout','10','--max-time','600','--proxy','http://127.0.0.1:18831','http://skillsbench-runtime.local/benchflow-env524.tar.gz','-o',str(archive)],check=True)
  subprocess.run(['gzip','-t',str(archive)],check=True)
  if (ROOT/'ready').exists():return
  # Stop only this VM's redundant setup script and its pip/uv descendants.
  procs={};roots=set()
  for p in Path('/proc').glob('[0-9]*/stat'):
   try:
    pid=int(p.parent.name);fields=p.read_text().rsplit(')',1)[1].split();args=(p.parent/'cmdline').read_bytes().split(b'\0');procs[pid]=int(fields[1])
    if b'/tmp/skillsbench-official-setup.sh' in args:roots.add(pid)
   except (OSError,ValueError):continue
  owned=set(roots)
  while True:
   more={pid for pid,parent in procs.items() if parent in owned}
   if more<=owned:break
   owned.update(more)
  for pid in owned:
   try:os.kill(pid,signal.SIGTERM)
   except ProcessLookupError:pass
  time.sleep(1)
  for pid in owned:
   try:
    fields=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
    if fields[0]!='Z':os.kill(pid,signal.SIGKILL)
   except (OSError,ProcessLookupError):pass
  env=ROOT/'env'
  if env.exists():env.rename(ROOT/('env.partial-before524-'+str(int(time.time()))))
  subprocess.run(['tar','-xzf',str(archive),'-C',str(ROOT)],check=True)
  version=subprocess.check_output([str(env/'bin/python'),'-c','from importlib.metadata import version; import benchflow; print(version("benchflow"))'],text=True).strip()
  assert version=='0.6.3',version
  (ROOT/'cached-runtime524.json').write_text(json.dumps(dict(at=time.time(),benchflow_version=version,source='shared ready environment',network_package_installs=0)))
  (ROOT/'ready').touch()
  print('CACHED_RUNTIME524_READY',flush=True)
if __name__=='__main__':main()
