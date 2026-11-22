import ast,io,os,shlex,subprocess,tarfile,threading
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
from power_agent import skills_task_payload_round410 as payloads


def test_task_split_preserves_payload_permissions_and_symlinks(tmp_path,monkeypatch):
    archive=tmp_path/'tasks.tar.gz'
    with tarfile.open(archive,'w:gz') as out:
        for task in ['first','second']:
            member=tarfile.TarInfo('tasks/'+task+'/task.toml');body=b'agent_timeout_sec = 3600\n'
            member.size=len(body);member.mode=0o640;out.addfile(member,io.BytesIO(body))
        link=tarfile.TarInfo('tasks/first/input-link');link.type=tarfile.SYMTYPE;link.linkname='task.toml';out.addfile(link)
    monkeypatch.setattr(payloads,'CACHE',tmp_path/'cache')
    directory=payloads.bundle_directory(archive)
    with tarfile.open(directory/'first.tar.gz') as result:
        assert result.extractfile('tasks/first/task.toml').read()==b'agent_timeout_sec = 3600\n'
        assert result.getmember('tasks/first/task.toml').mode==0o640
        assert result.getmember('tasks/first/input-link').linkname=='task.toml'
        assert all('tasks/second/' not in m.name for m in result)
    assert payloads.bundle_directory(archive)==directory


def test_interrupted_chunk_keeps_received_bytes_and_resumes(tmp_path,monkeypatch):
    content=bytes(range(256))*9000
    source=tmp_path/'runtime.tar.gz';source.write_bytes(content);destination=tmp_path/'remote.tar.gz'
    requests=[]
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            start,end=map(int,self.headers['Range'][6:].split('-'));requests.append((start,end))
            body=content[start:end+1]
            self.send_response(206);self.send_header('Content-Length',str(len(body)));self.send_header('Content-Range',f'bytes {start}-{end}/{len(content)}');self.end_headers()
            if len(requests)==1:
                self.wfile.write(body[:65536]);self.wfile.flush();self.close_connection=True
            else:self.wfile.write(body)
        def log_message(self,*args):pass
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    tree=ast.parse(Path('scripts/run_skillsbench_official_round310.py').read_text())
    node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='upload')
    def command(session,text,**kwargs):
        text=text.replace('--proxy http://127.0.0.1:18831',"--noproxy '*'")
        result=subprocess.run(text,shell=True,text=True,capture_output=True)
        assert result.returncode==0,result.stderr
        return result.stdout
    namespace=dict(Path=Path,os=os,shlex=shlex,command=command)
    exec(compile(ast.Module(body=[node],type_ignores=[]),'<upload>','exec'),namespace)
    monkeypatch.setenv('SKILLSBENCH_RUNTIME_ASSET_PROXY','1')
    try:
        namespace['upload'](None,source,str(destination),asset_url=f'http://127.0.0.1:{server.server_port}/runtime')
        assert destination.read_bytes()==content
        assert requests[1][0]==65536
    finally:server.shutdown();server.server_close()
