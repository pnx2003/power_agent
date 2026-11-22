"""Wait for the replacement Qwen3.5 service, retaining the same task records."""
import concurrent.futures
import json
import os
from pathlib import Path
import signal
import subprocess
import time
import urllib.request

R=Path('/cpfs01/pnx/power_agent')
D=R/'artifacts/qwen35_remote_takeover_round580_20261113'
Q=R/'artifacts/qwen35_paper_gaps_round579_20261112'
PY=R/'artifacts/clawarena_team_env_round305/bin/python'
MODEL='Qwen/Qwen3.5-35B-A3B'
OP=urllib.request.build_opener(urllib.request.ProxyHandler({}))


def write(name,value):
    p=D/name;t=p.with_suffix('.tmp580');t.write_text(json.dumps({**value,'at':time.time()},indent=2));t.replace(p)


def probe(port):
    endpoint=f'http://109.22.128.160:{port}'
    try:
        with OP.open(endpoint+'/v1/models',timeout=4) as response:
            if not any(x['id']==MODEL for x in json.load(response).get('data',[])):return None
        body=dict(text='Reply READY.',sampling_params=dict(max_new_tokens=4,temperature=0),return_logprob=True)
        request=urllib.request.Request(endpoint+'/generate',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
        with OP.open(request,timeout=60) as response:
            if not json.load(response).get('meta_info',{}).get('output_token_logprobs'):return None
        return endpoint
    except (OSError,ValueError):return None


def alive(pid):
    try:return Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[0]!='Z'
    except FileNotFoundError:return False


def main():
    D.mkdir(parents=True,exist_ok=True)
    write('status.json',dict(phase='waiting_for_qwen35',host='109.22.128.160',previous_host='109.22.128.162'))
    endpoint=None
    while endpoint is None:
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            endpoint=next((value for value in pool.map(probe,[18600,8000,18610,30000]) if value),None)
        if endpoint is None:time.sleep(30)
    write('status.json',dict(phase='moving_queue',endpoint=endpoint,native_generation_verified=True))
    old_state=Q/'remote/supervisor.json'
    old=json.loads(old_state.read_text());pid=old['supervisor_pid']
    if alive(pid):
        assert str(old_state).encode() in Path(f'/proc/{pid}/cmdline').read_bytes()
        os.kill(pid,signal.SIGTERM)
        while alive(pid):time.sleep(.5)
    reg=json.loads((Q/'registration.json').read_text())
    write('previous_registration.json',reg)
    reg['remote_endpoint']=endpoint
    reg['replacement580']=dict(at=time.time(),previous='http://109.22.128.162:18600',current=endpoint,
                              preserve_first_valid=True,window_hours=15)
    for item in reg['jobs']:
        if item['lane']!='remote':continue
        file=Path(item['spec']);job=json.loads(file.read_text());job.pop('admission_deadline_epoch579',None)
        manifest=Path(item['folder'])/'terminal_manifest.json'
        if manifest.exists():
            offsets={}
            for row in json.loads(manifest.read_text()).get('rows',[]):offsets[row['task']]=offsets.get(row['task'],0)+1
            job['unstarted_attempt_offsets']=offsets
        file.write_text(json.dumps(job,indent=2))
    tmp=Q/'registration.remote580.tmp';tmp.write_text(json.dumps(reg,indent=2));tmp.replace(Q/'registration.json')
    env={k:v for k,v in os.environ.items() if k.lower() not in ('http_proxy','https_proxy','all_proxy')}
    env.update(PYTHONPATH=str(R)+':/cpfs01/pnx/terminal-bench-2-1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',AGENTBAY_LOG_LEVEL='CRITICAL',LITELLM_LOCAL_MODEL_COST_MAP='True')
    with (Q/'remote/queue.log').open('ab') as log:
        child=subprocess.Popen([str(PY),str(R/'scripts/process_supervisor_round457.py'),'--state',str(old_state),
            '--',str(PY),str(R/'scripts/queue_paper_gaps_round579.py'),'--lane','remote'],cwd=R,env=env,
            stdin=subprocess.DEVNULL,stdout=log,stderr=log)
    write('status.json',dict(phase='running_on_replacement',endpoint=endpoint,queue_supervisor_pid=child.pid,
        native_generation_verified=True,local_primary_unchanged=True,record_directory=str(Q)))
    child.wait()


if __name__=='__main__':main()
