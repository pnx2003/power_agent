import os,subprocess,sys,json,time
from pathlib import Path
ROOT=Path('/cpfs01/pnx/power_agent');R=ROOT/'artifacts/qwen35_resume_round482_20261102'
env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',TOKIO_WORKER_THREADS='2',TOKENIZERS_PARALLELISM='false',PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
for k in list(env):
 if k.lower() in ['http_proxy','https_proxy','all_proxy']:env.pop(k)
command=[sys.executable,'-m','sglang.launch_server','--model-path','/cpfs01/models/Qwen/Qwen3.5-35B-A3B','--served-model-name','Qwen/Qwen3.5-35B-A3B','--host','0.0.0.0','--port','18600','--tp-size','8','--dtype','bfloat16','--mem-fraction-static','.68','--context-length','262144','--reasoning-parser','qwen3','--tool-call-parser','qwen3_coder','--max-running-requests','12','--max-queued-requests','256','--chunked-prefill-size','4096','--max-prefill-tokens','4096','--disable-custom-all-reduce','--cuda-graph-max-bs','12']
with (R/'local_model.log').open('a') as log:
 p=subprocess.Popen([sys.executable,str(ROOT/'scripts/process_supervisor_round457.py'),'--state',str(R/'local_model_supervisor.json'),'--',*command],cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
(R/'local_model_launch.json').write_text(json.dumps(dict(at=time.time(),pid=p.pid,command=command),indent=2));print(p.pid)
