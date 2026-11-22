from contextlib import contextmanager
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import urllib.request

import pytest

from scripts.dlc_service_supervisor_round354 import model_command


def wait_until(predicate,timeout=10):
    deadline=time.monotonic()+timeout
    while time.monotonic()<deadline:
        value=predicate()
        if value:return value
        time.sleep(.03)
    raise AssertionError('Supervisor did not reach the expected state')


@contextmanager
def running_service(tmp_path,evaluation_body,missing_interpreter=False):
    tmp_path.mkdir(parents=True,exist_ok=True)
    with socket.socket() as sock:sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
    fake=tmp_path/'model.py'
    fake.write_text('''import http.server,json,os,sys
class Handler(http.server.BaseHTTPRequestHandler):
 def do_GET(self):
  body=json.dumps(dict(model_path='/models/Qwen3.5-35B-A3B',pid=os.getpid())).encode()
  self.send_response(200);self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
 def log_message(self,*args):pass
http.server.ThreadingHTTPServer(('127.0.0.1',int(sys.argv[1])),Handler).serve_forever()
''')
    evaluation=tmp_path/'evaluation.py';evaluation.write_text(evaluation_body)
    model=[sys.executable,str(fake),str(port)]
    command=[str(tmp_path/'missing-python')] if missing_interpreter else [sys.executable,str(evaluation)]
    code=('from scripts.dlc_service_supervisor_round354 import ServiceSupervisor; '
          f'ServiceSupervisor({model!r},{command!r},{str(tmp_path)!r},"http://127.0.0.1:{port}",'
          'restart_delay=.05,poll_interval=.02,health_interval=.05,health_timeout=3,startup_timeout=10).run()')
    log=(tmp_path/'supervisor.log').open('w')
    process=subprocess.Popen([sys.executable,'-u','-c',code],cwd='/cpfs01/pnx/power_agent',
        stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    def state():
        path=tmp_path/'service_status.json'
        return json.loads(path.read_text()) if path.exists() else {}
    def request():
        opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(f'http://127.0.0.1:{port}/model_info',timeout=1) as response:return json.load(response)
    try:
        wait_until(lambda:state().get('model_ready'))
        yield process,state,request
    finally:
        if process.poll() is None:process.terminate()
        try:process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            current=state()
            for pid in [current.get('model_pid'),current.get('evaluation_pid'),process.pid]:
                if pid:
                    try:os.killpg(pid,signal.SIGKILL)
                    except ProcessLookupError:pass
            process.wait()
        log.close()


@pytest.mark.parametrize('body,expected_state,code',[
    ('print("evaluation complete")','exited',0),
    ('raise RuntimeError("simulated evaluation failure")','failed',1),
])
def test_evaluation_exit_keeps_same_model_and_dlc_main_alive(tmp_path,body,expected_state,code):
    with running_service(tmp_path,body) as (process,state,request):
        wait_until(lambda:state().get('evaluation_state')==expected_state)
        model_pid=state()['model_pid'];time.sleep(.12)
        assert process.poll() is None
        assert request()['pid']==model_pid
        assert state()['evaluation_exit_code']==code and state()['model_start_count']==1


def test_killed_evaluation_does_not_kill_model(tmp_path):
    with running_service(tmp_path,'import time; time.sleep(300)') as (process,state,request):
        wait_until(lambda:state().get('evaluation_state')=='running')
        model_pid=state()['model_pid'];os.kill(state()['evaluation_pid'],signal.SIGKILL)
        wait_until(lambda:state().get('evaluation_state')=='failed')
        assert state()['evaluation_exit_code']==-signal.SIGKILL
        assert process.poll() is None and request()['pid']==model_pid


def test_missing_evaluation_python_still_leaves_serving_online(tmp_path):
    with running_service(tmp_path,'',missing_interpreter=True) as (process,state,request):
        wait_until(lambda:state().get('evaluation_state')=='start_failed')
        assert process.poll() is None and request()['pid']==state()['model_pid']


def test_model_crash_restarts_serving_without_rerunning_evaluation(tmp_path):
    marker=tmp_path/'evaluations.txt'
    body=f'from pathlib import Path\np=Path({str(marker)!r})\np.open("a").write("run\\n")\n'
    with running_service(tmp_path,body) as (process,state,request):
        wait_until(lambda:state().get('evaluation_state')=='exited')
        old_model=state()['model_pid'];os.kill(old_model,signal.SIGKILL)
        wait_until(lambda:state().get('model_start_count',0)>=2 and state().get('model_ready'))
        assert process.poll() is None and request()['pid']!=old_model
        assert marker.read_text().splitlines()==['run']
        os.kill(process.pid,signal.SIGHUP);time.sleep(.12)
        assert process.poll() is None and request()['pid']==state()['model_pid']


def test_serving_parameters_match_the_users_command():
    command=model_command('/python',18600)
    assert command[:3]==['/python','-m','sglang.launch_server']
    params=dict(zip(command[3::2],command[4::2]))
    assert params=={'--model-path':'/cpfs01/models/Qwen/Qwen3.5-35B-A3B',
        '--served-model-name':'Qwen/Qwen3.5-35B-A3B','--host':'0.0.0.0','--port':'18600',
        '--tp-size':'8','--dtype':'bfloat16','--mem-fraction-static':'0.68','--context-length':'262144',
        '--reasoning-parser':'qwen3','--tool-call-parser':'qwen3_coder',
        '--max-running-requests':'12','--max-queued-requests':'256',
        '--chunked-prefill-size':'4096','--max-prefill-tokens':'4096'}


def test_original_bash_entrypoint_keeps_dlc_alive_after_evaluation_failure(tmp_path):
    import urllib.request
    with socket.socket() as sock:sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
    model=tmp_path/'fake_model.py'
    model.write_text('''import http.server,json,os,sys
class Handler(http.server.BaseHTTPRequestHandler):
 def do_GET(self):
  body=json.dumps(dict(model_path='/models/Qwen3.5-35B-A3B',pid=os.getpid())).encode()
  self.send_response(200);self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
 def log_message(self,*args):pass
http.server.ThreadingHTTPServer(('127.0.0.1',int(sys.argv[1])),Handler).serve_forever()
''')
    serving=tmp_path/'serving-python'
    serving.write_text(f'''#!{sys.executable}
import os,sys
if sys.argv[1:3]==['-m','sglang.launch_server']:
 port=sys.argv[sys.argv.index('--port')+1]
 os.execv(sys.executable,[sys.executable,{str(model)!r},port])
os.execv(sys.executable,[sys.executable,*sys.argv[1:]])
''');serving.chmod(0o700)
    evaluation=tmp_path/'failing-evaluation-python';evaluation.write_text('#!/bin/sh\nexit 7\n');evaluation.chmod(0o700)
    env=dict(os.environ,DLC_EXPORT_DIR=str(tmp_path/'export'),SERVE_PYTHON=str(serving),
        EVAL_PYTHON=str(evaluation),MODEL_PORT=str(port))
    log=(tmp_path/'launcher.log').open('w')
    process=subprocess.Popen(['bash','/cpfs01/pnx/power_agent/scripts/run_dlc_late_round353.sh','seed111_part01'],
        env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    path=tmp_path/'export/runs/seed111_part01/service_status.json'
    def failed():
        data=json.loads(path.read_text()) if path.exists() else {}
        return data if data.get('evaluation_state')=='failed' else None
    try:
        data=wait_until(failed,timeout=15)
        assert data['evaluation_exit_code']==7 and process.poll() is None
        opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(f'http://127.0.0.1:{port}/model_info',timeout=2) as response:answer=json.load(response)
        assert answer['pid']==data['model_pid'] and data['supervisor_pid']==process.pid
    finally:
        if process.poll() is None:process.terminate()
        process.wait(timeout=10);log.close()
