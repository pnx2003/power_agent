"""Warm the four-GPU service, drain the old decoder, then retain its public endpoint."""
import fcntl
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import time
import urllib.request

R=Path('/cpfs01/pnx/power_agent')
D=R/'artifacts/local_qwen36_tp4_round569_20261110'
PY=R/'artifacts/clawarena_team_env_round305/bin/python'
opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))

def write(phase,**fields):
    p=D/'status.tmp';p.write_text(json.dumps(dict(at=time.time(),phase=phase,**fields),indent=2));p.replace(D/'status.json')

def get(port,path):
    with opener.open(f'http://127.0.0.1:{port}/{path}',timeout=4) as response:
        data=response.read()
        return json.loads(data) if data else {}

def main():
    spec=json.loads((D/'launch.json').read_text())
    env={k:v for k,v in os.environ.items() if k.lower() not in ('http_proxy','https_proxy','all_proxy')}
    env.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    def launch(label,command):
        with (D/(label+'.log')).open('ab') as log:
            return subprocess.Popen([str(PY),str(R/'scripts/process_supervisor_round457.py'),
                '--state',str(D/(label+'_supervisor.json')),'--',*command],cwd=R,env=env,
                stdin=subprocess.DEVNULL,stdout=log,stderr=log)
    model=launch('model',spec['command'])
    write('warming_four_gpu_model',model_supervisor=model.pid,gpus=spec['gpus'])
    deadline=time.time()+1800
    while time.time()<deadline:
        if model.poll() is not None:raise RuntimeError('Four-GPU model exited; original model retained')
        try:
            info=get(18611,'get_model_info')
            assert 'Qwen3.6-35B-A3B' in info['model_path']
            get(18611,'health')
            body=dict(model='Qwen/Qwen3.6-35B-A3B',messages=[dict(role='user',content='Reply READY.')],max_tokens=32,temperature=0,chat_template_kwargs=dict(enable_thinking=False))
            req=urllib.request.Request('http://127.0.0.1:18611/v1/chat/completions',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
            with opener.open(req,timeout=120) as response:proof=json.load(response)
            assert proof['choices'][0]['message']['content']
            (D/'generation_proof.json').write_text(json.dumps(proof,indent=2))
            break
        except (OSError,ValueError,KeyError,AssertionError):time.sleep(5)
    else:raise RuntimeError('Four-GPU warmup deadline; original model retained')
    held={};slots=Path(spec['slot_directory']);slots.mkdir(parents=True,exist_ok=True)
    write('draining_old_requests',model_supervisor=model.pid,gpus=spec['gpus'])
    while True:
        for index in range(12):
            if index in held:continue
            handle=(slots/f'host_0_{index}').open('a')
            try:fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:handle.close();continue
            held[index]=handle
        load=get(18610,'get_load')
        running=sum(x.get('num_reqs',x.get('running_details',{}).get('num_reqs',0))+(x.get('num_waiting_reqs') or 0) for x in load)
        write('draining_old_requests',slots_held=len(held),old_running=running,gpus=spec['gpus'])
        if running==0 and len(held)==12:break
        time.sleep(3)
    pid=spec['old_guardian'];p=Path(f'/proc/{pid}/cmdline')
    if p.exists() and b'guardian_supervisor.json' in p.read_bytes():os.kill(pid,signal.SIGTERM)
    else:raise RuntimeError('Old guardian identity changed; original service retained')
    while True:
        with socket.socket() as s:
            if s.connect_ex(('127.0.0.1',18610))!=0:break
        time.sleep(1)
    proxy=launch('proxy',[str(PY),str(R/'scripts/local_qwen36_proxy_round569.py')])
    for _ in range(60):
        if proxy.poll() is not None:raise RuntimeError('Public endpoint proxy exited')
        try:get(18610,'health');break
        except OSError:time.sleep(.5)
    else:raise RuntimeError('Public endpoint did not become ready')
    request=urllib.request.Request('http://127.0.0.1:18610/v1/chat/completions',
        data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
    with opener.open(request,timeout=120) as response:public_proof=json.load(response)
    assert public_proof['choices'][0]['message']['content']
    (D/'public_generation_proof.json').write_text(json.dumps(public_proof,indent=2))
    for handle in held.values():handle.close()
    write('ready',model_supervisor=model.pid,proxy_supervisor=proxy.pid,gpus=spec['gpus'],tp_size=4,
          endpoint='http://109.22.117.207:18610',backend='http://127.0.0.1:18611',generation_verified=True)
    (R/'artifacts/local_qwen_service_current.json').write_text(json.dumps(dict(
        at=time.time(),model='Qwen/Qwen3.6-35B-A3B',tp_size=4,gpus=spec['gpus'],
        endpoint='http://109.22.117.207:18610',status=str(D/'status.json')),indent=2))
    while model.poll() is None and proxy.poll() is None:time.sleep(10)
    raise RuntimeError('Model or proxy stopped; inspect service logs')

if __name__=='__main__':
    try:main()
    except Exception as error:
        write('needs_attention',error=str(error))
        raise
