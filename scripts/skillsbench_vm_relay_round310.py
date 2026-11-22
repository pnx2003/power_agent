"""HTTP transport relay; the official runner and agent remain unmodified."""
import json,os,queue,threading,uuid
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
KEY=Path('/tmp/skillsbench-official/relay.key').read_text().strip()
jobs=queue.Queue();pending={};lock=threading.Lock()
class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):pass
    def response(self,status,body=b'',kind='application/json'):
        if isinstance(body,str):body=body.encode()
        self.send_response(status);self.send_header('Content-Type',kind);self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
    def authorized(self):return self.headers.get('X-Relay-Key')==KEY
    def do_GET(self):
        if self.path=='/health':return self.response(200,json.dumps({'status':'ok','pending':len(pending)}))
        if self.path=='/rpc/pull':
            if not self.authorized():return self.response(403)
            try:job=jobs.get(timeout=15)
            except queue.Empty:return self.response(204)
            return self.response(200,json.dumps(job))
        if self.path.endswith('/models'):return self.response(200,json.dumps({'object':'list','data':[{'id':'Qwen/Qwen3.5-35B-A3B','object':'model'}]}))
        self.response(404)
    def do_POST(self):
        body=self.rfile.read(int(self.headers.get('Content-Length','0')))
        if self.path.startswith('/rpc/complete/'):
            if not self.authorized():return self.response(403)
            identifier=self.path.rsplit('/',1)[1]
            with lock:holder=pending.get(identifier)
            if holder is None:return self.response(404)
            holder['response']=json.loads(body);holder['event'].set();return self.response(200,'{}')
        if not (self.path.endswith('/chat/completions') or self.path.endswith('/responses')):return self.response(404)
        identifier=uuid.uuid4().hex;holder={'event':threading.Event()}
        with lock:pending[identifier]=holder
        jobs.put({'id':identifier,'path':self.path,'body':json.loads(body)})
        try:
            if not holder['event'].wait(1300):return self.response(504,'{"error":"Model relay timed out"}')
            response=holder['response'];self.response(response['status'],response['body'],response.get('content_type','application/json'))
        finally:
            with lock:pending.pop(identifier,None)
ThreadingHTTPServer(('0.0.0.0',18811),Handler).serve_forever()
