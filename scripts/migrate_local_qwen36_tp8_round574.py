"""Warm TP8, finish in-flight model calls, then retain the benchmark endpoint."""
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
D=R/'artifacts/local_qwen36_tp8_round574_20261112'
OLD=R/'artifacts/local_qwen36_tp4_round569_20261110'
PY=R/'artifacts/clawarena_team_env_round305/bin/python'
OP=urllib.request.build_opener(urllib.request.ProxyHandler({}))

def write(phase,**fields):
    p=D/'status.tmp';p.write_text(json.dumps(dict(at=time.time(),phase=phase,**fields),indent=2));p.replace(D/'status.json')

def get(port,path):
    with OP.open(f'http://127.0.0.1:{port}/{path}',timeout=5) as response:
        data=response.read();return json.loads(data) if data else {}

def completion(port):
    body=dict(model='Qwen/Qwen3.6-35B-A3B',messages=[dict(role='user',content='Reply READY.')],
        max_tokens=32,temperature=0,chat_template_kwargs=dict(enable_thinking=False))
    request=urllib.request.Request(f'http://127.0.0.1:{port}/v1/chat/completions',
        data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
    with OP.open(request,timeout=120) as response:proof=json.load(response)
    assert proof['choices'][0]['message']['content']
    return proof

def main():
    spec=json.loads((D/'launch.json').read_text())
    env={k:v for k,v in os.environ.items() if k.lower() not in ('http_proxy','https_proxy','all_proxy')}
    env.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    def launch(label,command,environment=env):
        with (D/(label+'.log')).open('ab') as log:
            return subprocess.Popen([str(PY),str(R/'scripts/process_supervisor_round457.py'),
                '--state',str(D/(label+'_supervisor.json')),'--',*command],cwd=R,env=environment,
                stdin=subprocess.DEVNULL,stdout=log,stderr=log)
    model=launch('model',spec['command'])
    write('warming_tp8',gpus=spec['gpus'],model_supervisor=model.pid)
    deadline=time.time()+1800
    while time.time()<deadline:
        if model.poll() is not None:raise RuntimeError('TP8 warmup failed; TP4 service retained')
        try:
            info=get(18612,'get_server_info');args=info.get('server_args',info)
            assert args['tp_size']==8
            get(18612,'health')
            proof=completion(18612)
            (D/'backend_generation_proof.json').write_text(json.dumps(proof,indent=2))
            break
        except (OSError,ValueError,KeyError,AssertionError):time.sleep(5)
    else:raise RuntimeError('TP8 warmup timeout; TP4 service retained')
    handles=[];slots=Path(spec['slot_directory']);slots.mkdir(parents=True,exist_ok=True)
    write('draining_tp4_requests',slots_held=0,target_slots=12)
    for index in range(12):
        handle=(slots/f'host_0_{index}').open('a')
        fcntl.flock(handle,fcntl.LOCK_EX)
        handles.append(handle)
        write('draining_tp4_requests',slots_held=len(handles),target_slots=12)
    while True:
        load=get(18610,'get_load')
        active=sum(x.get('num_reqs',0)+(x.get('num_waiting_reqs') or 0) for x in load)
        if active==0:break
        write('draining_tp4_requests',slots_held=12,old_running=active)
        time.sleep(1)
    owner=json.loads((OLD/'migration_supervisor.json').read_text())['supervisor_pid']
    proc=Path(f'/proc/{owner}/cmdline')
    if not proc.exists() or str(OLD/'migration_supervisor.json').encode() not in proc.read_bytes():
        raise RuntimeError('TP4 supervisor identity changed; no process stopped')
    os.kill(owner,signal.SIGTERM)
    while True:
        with socket.socket() as stream:
            if stream.connect_ex(('127.0.0.1',18610))!=0:break
        time.sleep(.5)
    proxy_env=dict(env,POWER_AGENT_BACKEND_URL='http://127.0.0.1:18612')
    proxy=launch('proxy',[str(PY),str(R/'scripts/local_qwen36_proxy_round569.py')],proxy_env)
    for _ in range(120):
        if proxy.poll() is not None:raise RuntimeError('TP8 public gateway exited')
        try:get(18610,'health');break
        except OSError:time.sleep(.5)
    else:raise RuntimeError('TP8 public gateway readiness timeout')
    proof=completion(18610)
    (D/'public_generation_proof.json').write_text(json.dumps(proof,indent=2))
    info=get(18610,'get_server_info');args=info.get('server_args',info);assert args['tp_size']==8
    (D/'server_verification.json').write_text(json.dumps({k:args.get(k) for k in [
        'tp_size','dtype','context_length','max_running_requests','max_total_tokens','mem_fraction_static']},indent=2))
    for handle in handles:handle.close()
    write('ready',tp_size=8,gpus=spec['gpus'],endpoint='http://109.22.117.207:18610',
        backend='http://127.0.0.1:18612',model_supervisor=model.pid,proxy_supervisor=proxy.pid,generation_verified=True)
    current=dict(at=time.time(),model='Qwen/Qwen3.6-35B-A3B',tp_size=8,gpus=spec['gpus'],
        endpoint='http://109.22.117.207:18610',status=str(D/'status.json'))
    (R/'artifacts/local_qwen_service_current.json').write_text(json.dumps(current,indent=2))
    (OLD/'status.json').write_text(json.dumps(dict(at=time.time(),phase='migrated_to_tp8',current_status=str(D/'status.json')),indent=2))
    while model.poll() is None and proxy.poll() is None:time.sleep(10)
    raise RuntimeError('TP8 model or proxy exited; inspect service logs')

if __name__=='__main__':
    try:main()
    except Exception as error:
        write('needs_attention',error=str(error))
        raise
