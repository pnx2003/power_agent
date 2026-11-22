"""Keep the requested local Qwen service within the shared GPUs' memory budget."""
import json
import os
from pathlib import Path
import subprocess
import time
import urllib.request

R=Path('/cpfs01/pnx/power_agent');D=R/'artifacts/qwen35_paper_completion_round552_20261108/model'
def write(value):
    p=D/'status.json';tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(dict(at=time.time(),**value),indent=2));tmp.replace(p)
def main():
    D.mkdir(exist_ok=True)
    env={k:v for k,v in os.environ.items() if k.lower() not in ('http_proxy','https_proxy','all_proxy')}
    env.update(PYTHONPATH=str(R),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    original=json.loads((R/'artifacts/local_qwen35_switch_round544_20261107/launch.json').read_text())['command']
    command=[value.replace('Qwen3.5-35B-A3B','Qwen3.5-35B-A3B') for value in original]
    command[command.index('--port')+1]='18620'
    command[command.index('--tp-size')+1]='4'
    # SGLang profiles the minimum free memory across ranks. Reserve8% of total
    # VRAM for temporary buffers, then cap the shared KV pool explicitly.
    for flag,value in {'--mem-fraction-static':'.92','--max-running-requests':'8','--chunked-prefill-size':'1024','--max-prefill-tokens':'1024','--cuda-graph-max-bs':'8'}.items():command[command.index(flag)+1]=value
    command+=['--max-total-tokens','262144','--max-mamba-cache-size','16']
    command=['/usr/bin/env','PYTHONPATH='+str(R/'scripts/qwen35_sglang_compat')+':'+str(R),
        'CUDA_VISIBLE_DEVICES=1,4,5,7','TORCHINDUCTOR_COMPILE_THREADS=1','MAX_JOBS=2','SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK=0',*command]
    (D/'launch.json').write_text(json.dumps(dict(command=command,shared_gpu_memory=True,model='Qwen/Qwen3.5-35B-A3B'),indent=2)+'\n')
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for attempt in range(1,4):
        with (D/f'model_{attempt}.log').open('ab') as log:
            child=subprocess.Popen(['/usr/bin/python',str(R/'scripts/process_supervisor_round457.py'),
                '--state',str(D/'model_supervisor.json'),'--',*command],cwd=R,env=env,
                stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
        write(dict(phase='starting',attempt=attempt,model_supervisor_pid=child.pid))
        checked=False
        while child.poll() is None:
            if not checked:
                try:
                    model=json.load(opener.open('http://127.0.0.1:18620/v1/models',timeout=3))['data'][0]['id']
                    assert model=='Qwen/Qwen3.5-35B-A3B'
                    request=urllib.request.Request('http://127.0.0.1:18620/v1/chat/completions',
                        data=json.dumps(dict(model=model,messages=[dict(role='user',content='Reply READY.')],max_tokens=64,
                            chat_template_kwargs=dict(enable_thinking=False))).encode(),headers={'Content-Type':'application/json'})
                    response=json.load(opener.open(request,timeout=120))
                    checked=True;write(dict(phase='ready',attempt=attempt,model=model,
                        model_supervisor_pid=child.pid,response_received=True,mem_fraction_static=.92,max_running_requests=8,
                        max_total_tokens=262144,chunked_prefill_size=1024,
                        endpoint='http://109.22.117.207:18620'))
                except Exception:
                    pass
            time.sleep(10)
        code=child.wait();write(dict(phase='restarting',attempt=attempt,exit_code=code))
        time.sleep(5)
    write(dict(phase='needs_attention',attempts=3))
if __name__=='__main__':main()
