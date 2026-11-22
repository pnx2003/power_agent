"""Keep SGLang serving independently of a finite or failed evaluation process."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

ROOT=Path('/cpfs01/pnx/power_agent')


def now():return datetime.now(timezone.utc).isoformat()


def model_command(python,port):
    return [python,'-m','sglang.launch_server',
        '--model-path','/cpfs01/models/Qwen/Qwen3.5-35B-A3B',
        '--served-model-name','Qwen/Qwen3.5-35B-A3B','--host','0.0.0.0','--port',str(port),
        '--tp-size','8','--dtype','bfloat16','--mem-fraction-static','0.68',
        '--context-length','262144','--reasoning-parser','qwen3','--tool-call-parser','qwen3_coder',
        '--max-running-requests','12','--max-queued-requests','256',
        '--chunked-prefill-size','4096','--max-prefill-tokens','4096']


def stop_group(process,grace=30):
    if process is None:return
    try:os.killpg(process.pid,signal.SIGTERM)
    except ProcessLookupError:pass
    try:process.wait(timeout=grace)
    except subprocess.TimeoutExpired:pass
    # The model's scheduler/GPU workers share this newly created process group.
    try:os.killpg(process.pid,signal.SIGKILL)
    except ProcessLookupError:pass
    process.wait()


class ServiceSupervisor:
    def __init__(self,model,evaluation,run_dir,model_url,*,restart_delay=30,
                 poll_interval=2,health_interval=30,health_timeout=300,startup_timeout=3600):
        self.model_command=model;self.evaluation_command=evaluation;self.run_dir=Path(run_dir)
        self.model_url=model_url;self.restart_delay=restart_delay;self.poll_interval=poll_interval
        self.health_interval=health_interval;self.health_timeout=health_timeout;self.startup_timeout=startup_timeout
        self.model=None;self.evaluation=None;self.model_log=None;self.evaluation_log=None
        self.stopping=False;self.model_starts=0;self.evaluation_attempted=False
        self.evaluation_state='waiting_for_model';self.evaluation_exit_code=None;self.last_model_exit_code=None
        self.ready=False;self.started=0;self.last_healthy=None;self.next_restart=0;self.next_health=0
        self.opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def status(self,phase):
        data=dict(at=now(),phase=phase,supervisor_pid=os.getpid(),hostname=socket.gethostname(),
            model_pid=self.model.pid if self.model else None,model_url=self.model_url,
            model_ready=self.ready,model_start_count=self.model_starts,last_model_exit_code=self.last_model_exit_code,
            evaluation_pid=self.evaluation.pid if self.evaluation else None,
            evaluation_state=self.evaluation_state,evaluation_exit_code=self.evaluation_exit_code,
            service_lifetime='Continues after evaluation completes or fails. Stops only on explicit supervisor termination or DLC/node termination.')
        target=self.run_dir/'service_status.json';temporary=target.with_suffix('.tmp')
        temporary.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n');temporary.replace(target)

    def probe(self):
        try:
            with self.opener.open(self.model_url+'/model_info',timeout=3) as response:data=json.load(response)
            return 'Qwen3.5-35B-A3B' in data.get('model_path','')
        except (urllib.error.URLError,TimeoutError,OSError,ValueError):return False

    def start_model(self):
        try:
            self.model=subprocess.Popen(self.model_command,cwd=ROOT,stdin=subprocess.DEVNULL,
                stdout=self.model_log,stderr=subprocess.STDOUT,start_new_session=True)
        except OSError as exc:
            self.model_log.write(f'[{now()}] Model start failed: {type(exc).__name__}: {exc}\n');self.model_log.flush()
            self.next_restart=time.monotonic()+self.restart_delay;return
        self.model_starts+=1;self.started=time.monotonic();self.last_healthy=None;self.ready=False;self.next_health=0
        print(f'[{now()}] SGLang started: pid={self.model.pid}; endpoint={self.model_url}',flush=True)

    def restart_model(self,reason):
        print(f'[{now()}] SGLang restart scheduled: {reason}',flush=True)
        stop_group(self.model);self.model=None;self.ready=False
        self.next_restart=time.monotonic()+self.restart_delay

    def start_evaluation(self):
        self.evaluation_attempted=True
        try:
            self.evaluation=subprocess.Popen(self.evaluation_command,cwd=ROOT,stdin=subprocess.DEVNULL,
                stdout=self.evaluation_log,stderr=subprocess.STDOUT,start_new_session=True)
            self.evaluation_state='running'
            print(f'[{now()}] Evaluation started: pid={self.evaluation.pid}',flush=True)
        except OSError as exc:
            self.evaluation_state='start_failed'
            self.evaluation_log.write(f'[{now()}] Evaluation start failed: {type(exc).__name__}: {exc}\n');self.evaluation_log.flush()
            print(f'[{now()}] Evaluation could not start; SGLang remains serving.',flush=True)

    def run(self):
        self.run_dir.mkdir(parents=True,exist_ok=True)
        self.model_log=(self.run_dir/'sglang.log').open('a',buffering=1)
        self.evaluation_log=(self.run_dir/'evaluation.log').open('a',buffering=1)
        def requested_stop(*_):self.stopping=True
        previous={sig:signal.signal(sig,requested_stop) for sig in (signal.SIGTERM,signal.SIGINT)}
        old_hup=signal.signal(signal.SIGHUP,signal.SIG_IGN)
        try:
            while not self.stopping:
                current=time.monotonic()
                if self.model is None:
                    if current>=self.next_restart:self.start_model()
                elif self.model.poll() is not None:
                    self.last_model_exit_code=self.model.returncode
                    self.restart_model(f'process exited with code {self.last_model_exit_code}')
                elif current>=self.next_health:
                    healthy=self.probe();current=time.monotonic()
                    self.next_health=current+(self.health_interval if healthy else min(5,self.health_interval))
                    if healthy:
                        if not self.ready:print(f'[{now()}] Model is ready; service will remain online after evaluation.',flush=True)
                        self.ready=True;self.last_healthy=current
                    elif self.last_healthy is not None and current-self.last_healthy>=self.health_timeout:
                        self.restart_model('health endpoint unavailable for five minutes')
                    elif self.last_healthy is None and current-self.started>=self.startup_timeout:
                        self.restart_model('startup readiness timed out')
                    else:self.ready=False
                if self.ready and not self.evaluation_attempted:self.start_evaluation()
                if self.evaluation is not None and self.evaluation_state=='running':
                    code=self.evaluation.poll()
                    if code is not None:
                        self.evaluation_exit_code=code;self.evaluation_state='exited' if code==0 else 'failed'
                        print(f'[{now()}] Evaluation exited with code {code}; SGLang remains online at {self.model_url}.',flush=True)
                self.status('serving' if self.ready else 'model_starting_or_restarting')
                time.sleep(self.poll_interval)
        finally:
            print(f'[{now()}] Explicit supervisor stop received; stopping evaluation and model.',flush=True)
            stop_group(self.evaluation,grace=120);stop_group(self.model)
            self.ready=False;self.status('stopped')
            self.model_log.close();self.evaluation_log.close()
            for sig,handler in previous.items():signal.signal(sig,handler)
            signal.signal(signal.SIGHUP,old_hup)


def main():
    os.umask(0o077)
    for key in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','all_proxy','ALL_PROXY'):os.environ.pop(key,None)
    parser=argparse.ArgumentParser();parser.add_argument('--pack',type=Path,required=True);parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--serve-python',default=sys.executable);parser.add_argument('--eval-python',required=True)
    parser.add_argument('--model-port',type=int,default=18600);parser.add_argument('--gateway-port',type=int,default=18753)
    parser.add_argument('--admission-hours',type=float,default=22);args=parser.parse_args()
    # Fail before model loading if this node already has a listener on the port.
    with socket.socket() as check:check.bind(('0.0.0.0',args.model_port))
    model_url=f'http://127.0.0.1:{args.model_port}'
    evaluation=[args.eval_python,'-u',str(ROOT/'scripts/dlc_late_evaluate_round353.py'),
        '--pack',str(args.pack),'--run-dir',str(args.run_dir),'--model-base',model_url,
        '--gateway-port',str(args.gateway_port),'--admission-hours',str(args.admission_hours)]
    ServiceSupervisor(model_command(args.serve_python,args.model_port),evaluation,args.run_dir,model_url).run()


if __name__=='__main__':main()
