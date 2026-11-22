"""System-supervised continuation manager, bounded by the registered time cap."""
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import time

from scripts.run_claw_priority_round616 import D,P,R,PY,prepare,report
from scripts.queue_evidence_round593 import alive,read,write
from scripts.analyze_evidence_round593 import score_rows


def environment():
    env={k:v for k,v in os.environ.items() if k.lower() not in ('http_proxy','https_proxy','all_proxy')}
    env.update(PYTHONPATH=str(R)+':/cpfs01/pnx/terminal-bench-2-1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',AGENTBAY_LOG_LEVEL='CRITICAL',LITELLM_LOCAL_MODEL_COST_MAP='True',PYTHONUNBUFFERED='1')
    return env


def launch(name,command,extra=None):
    state=D/(name+'_supervisor.json')
    if alive(read(state).get('supervisor_pid',0)):
        return
    env=environment()
    env.update(extra or {})
    with (D/(name+'.log')).open('ab') as log:
        child=subprocess.Popen([str(PY),str(R/'scripts/process_supervisor_round457.py'),'--state',str(state),'--',*map(str,command)],cwd=R,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
    print(json.dumps(dict(at=time.time(),launched=name,pid=child.pid)),flush=True)


def snapshot(final=False):
    jobs=read(D/'registration.json')['jobs']
    counts={j['id']:len(score_rows(j)) for j in jobs}
    report(jobs,counts,read(D/'decisions.json'),final=final,
           output='final_validation.json' if final else 'detailed_results.json')


def stop():
    jobs=read(D/'registration.json').get('jobs',[])
    states=[D/'controller_supervisor.json']+[Path(j['folder'])/'supervisor.json' for j in jobs]
    states += [D/'local_model_supervisor.json',D/'pool_supervisor.json',D/'audio_supervisor.json']
    stopped=[]
    for state in states:
        pid=read(state).get('supervisor_pid',0)
        if alive(pid):
            try:
                os.kill(pid,signal.SIGTERM);stopped.append(dict(state=str(state),pid=pid))
            except ProcessLookupError:
                pass
    write(D/'service_cleanup.json',dict(at=time.time(),stopped=stopped))


def main():
    prepare()
    window=read(D/'window.json')
    stopping=False
    def request_stop(*_):
        nonlocal stopping
        stopping=True
    signal.signal(signal.SIGTERM,request_stop)
    signal.signal(signal.SIGINT,request_stop)
    with (D/'service.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        last_snapshot=0
        skills=D.parent/'skills_priority_round620_20261117'
        def work_pending():
            return not (D/'finished.json').exists() or (
                (skills/'protocol.json').exists() and not (skills/'finished.json').exists())
        while not stopping and time.time()<window['deadline_epoch'] and work_pending():
            launch('local_model',read(D/'local_model_launch.json')['command'],dict(CUDA_VISIBLE_DEVICES='0,1,2,3,4,5,6,7',SGLANG_DISABLE_CUDNN_CHECK='1',SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK='0',TOKENIZERS_PARALLELISM='false',PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'))
            launch('pool',[PY,R/'scripts/evidence_pool_round593.py'])
            launch('audio',[R/'artifacts/gemma_audio_round421_20261030/env/bin/python',R/'scripts/serve_gemma_audio_round552.py'],dict(CUDA_VISIBLE_DEVICES='7',GEMMA_MEMORY_FRACTION='.23',GEMMA_RUN_DIR=str(D/'gemma'),TOKENIZERS_PARALLELISM='false'))
            if not (D/'finished.json').exists():
                launch('controller',[PY,'-u',R/'scripts/run_claw_priority_round616.py'])
            write(D/'service_status.json',dict(at=time.time(),deadline_epoch=window['deadline_epoch'],manager_pid=os.getpid(),
                services={name:dict(alive=alive(read(D/(name+'_supervisor.json')).get('supervisor_pid',0)),state=read(D/(name+'_supervisor.json'))) for name in ['local_model','pool','audio','controller']}))
            if time.time()-last_snapshot>=600:
                try:
                    snapshot()
                except Exception as error:
                    write(D/'analysis_error.json',dict(at=time.time(),error=repr(error)))
                last_snapshot=time.time()
            time.sleep(30)
        stop()
        time.sleep(25)
        snapshot(final=True)
        write(D/'service_finished.json',dict(at=time.time(),reason='requested_stop' if stopping else 'deadline' if time.time()>=window['deadline_epoch'] else 'campaign_finished'))


if __name__=='__main__':
    main()
