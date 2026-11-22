"""Cache the original mteb verifier requirements without running task tests."""
import json,os,posixpath,subprocess,tarfile,time
from pathlib import Path
R=Path('/cpfs01/pnx/power_agent');D=R/'artifacts/mteb_verifier_cache_round543_20261107'
UV='/cpfs01/pnx/terminal-bench-2-1/pnx/cache/uv-x86_64-unknown-linux-gnu/uv';PY='/cpfs01/pnx/terminal-bench-2-1/pnx/cache/cpython-3.13.9-linux-x86_64-gnu/bin/python3.13'
def write(name,value):
 D.mkdir(exist_ok=True);p=D/name;t=p.with_suffix('.tmp');t.write_text(json.dumps(dict(at=time.time(),**value),indent=2));t.replace(p)
def main():
 if (D/'ready.json').exists():return
 env={k:v for k,v in os.environ.items() if k.lower() not in ('http_proxy','https_proxy','all_proxy')};env.update(UV_HTTP_TIMEOUT='600',UV_CONCURRENT_DOWNLOADS='16',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
 cache=D/'uv-cache';pins=['pytest==8.4.1','mteb==1.36.8','pytest-json-ctrf==0.3.5']
 args=[UV,'tool','run','--cache-dir',str(cache),'--index-url','https://mirrors.aliyun.com/pypi/simple','-p',PY]
 for pin in pins:args+=['-w',pin]
 args+=['pytest','--version'];write('status.json',dict(phase='fetching_original_requirements',pins=pins))
 with (D/'download.log').open('ab') as log:r=subprocess.run(args,env=env,stdout=log,stderr=log,timeout=7200)
 if r.returncode:write('status.json',dict(phase='download_failed',returncode=r.returncode));return
 args.insert(3,'--offline')
 with (D/'offline.log').open('ab') as log:r=subprocess.run(args,env=env,stdout=log,stderr=log,timeout=600)
 if r.returncode:write('status.json',dict(phase='offline_validation_failed',returncode=r.returncode));return
 write('status.json',dict(phase='packing_cache'));archive=D/'verifier-cache.tar.gz';part=archive.with_suffix('.partial')
 def relative_links(info):
  if info.issym() and info.linkname.startswith(str(cache)+'/'):
   info.linkname=posixpath.relpath(info.linkname[len(str(cache))+1:],posixpath.dirname(info.name))
  return info
 with tarfile.open(part,'w:gz',compresslevel=1) as tar:
  for name in ['wheels-v5','archive-v0','simple-v18']:
   if (cache/name).exists():tar.add(cache/name,arcname=name,filter=relative_links)
 part.replace(archive);ready=dict(phase='ready',archive=str(archive),bytes=archive.stat().st_size,original_pins=pins,offline_validated=True,model_calls=0,task_assertions_executed=False)
 write('ready.json',ready);write('status.json',ready)
if __name__=='__main__':main()
