"""Cache original heavy verifier dependencies once, without model or test calls."""
import json,os,posixpath,subprocess,tarfile,time
from pathlib import Path
R=Path('/cpfs01/pnx/power_agent');D=R/'artifacts/tb_verifier_cache_round535_20261106';UV='/cpfs01/pnx/terminal-bench-2-1/pnx/cache/uv-x86_64-unknown-linux-gnu/uv';PY='/cpfs01/pnx/terminal-bench-2-1/pnx/cache/cpython-3.13.9-linux-x86_64-gnu/bin/python3.13'
def write(x):
 p=D/'status.json';t=p.with_suffix('.tmp');t.write_text(json.dumps(dict(at=time.time(),**x),indent=2));t.replace(p)
def main():
 D.mkdir(exist_ok=True);cache=D/'uv-cache'
 if (D/'ready.json').exists():return
 env=dict(os.environ,UV_HTTP_TIMEOUT='120',UV_CONCURRENT_DOWNLOADS='8')
 for k in list(env):
  if k.lower() in ('http_proxy','https_proxy','all_proxy'):env.pop(k)
 pins=[['torch==2.7.1'],['torch==2.7.0','transformers==4.55.0']]
 for index,packages in enumerate(pins):
  args=[UV,'tool','run','--cache-dir',str(cache),'--index-url','https://mirrors.aliyun.com/pypi/simple','-p',PY,'-w','pytest==8.4.1','-w','pytest-json-ctrf==0.3.5']
  for pkg in packages:args+=['-w',pkg]
  args+=['pytest','--version'];write(dict(phase='fetching_exact_dependencies',index=index,pins=packages,model_calls=0))
  with (D/f'dependencies{index}.log').open('ab') as log:result=subprocess.run(args,env=env,stdout=log,stderr=log,timeout=3600)
  if result.returncode:write(dict(phase='download_failed',index=index,returncode=result.returncode));return
  # Resolve the identical pins again in offline mode before publishing cache.
  args.insert(3,'--offline')
  with (D/f'offline{index}.log').open('ab') as log:result=subprocess.run(args,env=env,stdout=log,stderr=log,timeout=300)
  if result.returncode:write(dict(phase='offline_validation_failed',index=index));return
 write(dict(phase='packing_cache',model_calls=0));archive=D/'verifier-cache.tar.gz';partial=archive.with_suffix('.partial')
 def relative_links(info):
  if info.issym() and info.linkname.startswith(str(cache)+'/'):
   target=info.linkname[len(str(cache))+1:];info.linkname=posixpath.relpath(target,posixpath.dirname(info.name))
  return info
 with tarfile.open(partial,'w:gz',compresslevel=1) as tar:
  for name in ['wheels-v5','archive-v0','simple-v18']:
   if (cache/name).exists():tar.add(cache/name,arcname=name,filter=relative_links)
 partial.replace(archive);ready=dict(at=time.time(),archive=str(archive),bytes=archive.stat().st_size,package_sets=pins,common_pins=['pytest==8.4.1','pytest-json-ctrf==0.3.5'],offline_validated=True,model_calls=0,task_assertions_executed=False)
 (D/'ready.json').write_text(json.dumps(ready,indent=2));write(dict(phase='ready',**{k:v for k,v in ready.items() if k!='at'}))
if __name__=='__main__':main()
