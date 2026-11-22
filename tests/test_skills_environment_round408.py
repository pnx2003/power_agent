import json
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
import subprocess,threading,urllib.request
from types import SimpleNamespace

from power_agent.skills_runtime_assets_round408 import serve_asset
from power_agent.skills_cached_image_round394 import install
from scripts.skills_build_transports_round398 import repair


def test_range_download_can_resume_without_repeating_received_bytes(tmp_path):
    content=bytes(range(256))*1000
    asset=tmp_path/'asset';asset.write_bytes(content)
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):serve_asset(self,asset)
        def do_HEAD(self):serve_asset(self,asset)
        def log_message(self,*args):pass
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    url=f'http://127.0.0.1:{server.server_port}/asset'
    try:
        with opener.open(urllib.request.Request(url,method='HEAD')) as r:
            assert r.headers['Content-Length']==str(len(content))
            assert r.headers['Accept-Ranges']=='bytes'
        chunks=[]
        for start,end in [(0,99999),(100000,len(content)-1)]:
            with opener.open(urllib.request.Request(url,headers={'Range':f'bytes={start}-{end}'})) as r:
                assert r.status==206
                assert r.headers['Content-Range']==f'bytes {start}-{end}/{len(content)}'
                chunks.append(r.read())
        assert b''.join(chunks)==content
    finally:server.shutdown();server.server_close()


def test_transport_patch_skips_nonroot_source_stage_and_is_idempotent(tmp_path):
    env=tmp_path/'fix-build-google-auto/environment';env.mkdir(parents=True)
    dockerfile=env/'Dockerfile'
    dockerfile.write_text('FROM bugswarm/cached-images:original AS source\nFROM ubuntu:20.04 AS final\nUSER root\nRUN apt-get update\n')
    cert=tmp_path/'ca';cert.write_text('same host trust bundle')
    repair(tmp_path,cert);once=dockerfile.read_text();repair(tmp_path,cert)
    assert dockerfile.read_text()==once
    first,second=once.split('FROM ubuntu:20.04 AS final')
    assert 'apt.conf.d' not in first
    assert 'COPY .skillsbench-ca-round405.crt' in second
    command=next(line[4:] for line in second.splitlines() if line.startswith('RUN printf'))
    assert subprocess.run(['sh','-n'],input=command,text=True).returncode==0


def test_cached_task_reuses_prepared_worker_without_new_vm(tmp_path):
    writes=[];calls=[]
    session=SimpleNamespace(session_id='prepared-worker',file_system=SimpleNamespace(
        write_file=lambda path,body:(writes.append((path,body)) or SimpleNamespace(success=True))))
    base=SimpleNamespace(D=tmp_path,command=lambda *args:None,
        run_task=lambda *args:(calls.append(args) or dict(valid=True,reward=0.0)))
    install(base)
    row=dict(task='citation-check',arm='thought05')
    result=base.run_task(session,row,3)
    assert result['valid'] and result['reward']==0.0
    assert calls[0][0] is session
    assert writes[0][1]=='FROM local/skillsbench-citation-check:latest\n'
    assert result['cached_image_round394']['reused_prepared_worker']
