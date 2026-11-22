"""Supervised model layout using the user's existing two eight-GPU hosts."""
import argparse,json,os,subprocess,sys,time,urllib.request
from pathlib import Path
ROOT=Path('/cpfs01/pnx/power_agent');RUN=ROOT/'artifacts/qwen_gemma_rebalance_round478_20261101'
OP=urllib.request.build_opener(urllib.request.ProxyHandler({}))
def main():
 p=argparse.ArgumentParser();p.add_argument('--role',choices=['qwen36','qwen35_gemma'],required=True);role=p.parse_args().role
 for k in list(os.environ):
  if k.lower() in ['http_proxy','https_proxy','all_proxy']:os.environ.pop(k)
 os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',TOKIO_WORKER_THREADS='2',PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',REBALANCE_ROLE=role)
 children=[]
 def launch(name,command,env=None,critical=True):
  with (RUN/(name+'.log')).open('a') as log:
   child=subprocess.Popen(command,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log)
  if critical:children.append(child)
  return child
 launch(role+'_compat',[sys.executable,'-u','scripts/qwen35_compat_proxy_round478.py'])
 version='3.6' if role=='qwen36' else '3.5';port=8000 if role=='qwen36' else 18601;fraction='.68' if role=='qwen36' else '.40'
 args=[sys.executable,'-m','sglang.launch_server','--model-path',f'/cpfs01/models/Qwen/Qwen{version}-35B-A3B','--served-model-name',f'Qwen/Qwen{version}-35B-A3B','--host','0.0.0.0','--port',str(port),'--tp-size','8','--dtype','bfloat16','--mem-fraction-static',fraction,'--context-length','262144','--reasoning-parser','qwen3','--tool-call-parser','qwen3_coder','--max-running-requests','12','--max-queued-requests','256','--chunked-prefill-size','4096','--max-prefill-tokens','4096']
 sampler=None
 if role=='qwen35_gemma':
  with (RUN/'memory_sampler.log').open('a') as log:
   sampler=subprocess.Popen([sys.executable,str(RUN/'memory_sampler.py')],cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=log)
 actor=launch(role+'_model',args);gemma=None;gemma_started=False
 while True:
  if sampler and sampler.poll() is not None:sampler=None
  for child in children:
   if child.poll() is not None:raise RuntimeError(f'Service {child.pid} exited: {child.returncode}')
  try:
   with OP.open(f'http://127.0.0.1:{port}/health',timeout=2) as response:healthy=response.status==200
  except OSError:healthy=False
  if healthy and role=='qwen35_gemma' and not gemma_started:
   env=dict(os.environ,CUDA_VISIBLE_DEVICES='7',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
   gemma=launch('gemma',[str(ROOT/'artifacts/gemma_audio_round421_20261030/env/bin/python'),'-u',str(ROOT/'scripts/serve_gemma_audio_round478.py')],env,critical=False)
   gemma_started=True
  (RUN/(role+'_service_status.json')).write_text(json.dumps(dict(at=time.time(),role=role,host=os.uname().nodename,model_ready=healthy,model_port=port,memory_fraction=float(fraction),max_running_requests=12,gemma_pid=gemma.pid if gemma else None,gemma_exit_code=gemma.poll() if gemma else None,children=[x.pid for x in children]),indent=2))
  time.sleep(5)
if __name__=='__main__':main()
