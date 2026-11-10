"""Forward model events as they arrive, including consumer disconnects."""
import json,queue,select,socket,threading,time,uuid
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path

def make_server(address,key):
 jobs=queue.Queue();pending={};lock=threading.Lock()
 class Handler(BaseHTTPRequestHandler):
  protocol_version='HTTP/1.1'
  def log_message(self,*args):pass
  def response(self,status,body='',kind='application/json'):
   body=body.encode() if isinstance(body,str) else body
   self.send_response(status);self.send_header('Content-Type',kind);self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
  def authorized(self):return self.headers.get('X-Relay-Key')==key
  def disconnected(self):
   return bool(select.select([self.connection],[],[],0)[0]) and self.connection.recv(1,socket.MSG_PEEK)==b''
  def do_GET(self):
   if self.path=='/health':return self.response(200,json.dumps(dict(status='ok',pending=len(pending),stream_protocol=2)))
   if self.path.startswith('/rpc/state/'):
    if not self.authorized():return self.response(403)
    with lock:exists=self.path.rsplit('/',1)[1] in pending
    return self.response(200 if exists else 404,'{}')
   if self.path=='/rpc/pull':
    if not self.authorized():return self.response(403)
    deadline=time.monotonic()+15
    while time.monotonic()<deadline:
     try:job=jobs.get(timeout=max(.01,deadline-time.monotonic()))
     except queue.Empty:return self.response(204)
     with lock:exists=job['id'] in pending
     if exists:return self.response(200,json.dumps(job))
    return self.response(204)
   if self.path.endswith('/models'):return self.response(200,json.dumps(dict(object='list',data=[])))
   return self.response(404)
  def do_POST(self):
   body=json.loads(self.rfile.read(int(self.headers.get('Content-Length','0'))))
   if self.path.startswith(('/rpc/chunk/','/rpc/complete/')):
    if not self.authorized():return self.response(403)
    with lock:holder=pending.get(self.path.rsplit('/',1)[1])
    if holder is None:return self.response(404)
    holder.put(body);return self.response(200,'{}')
   if not self.path.endswith(('/chat/completions','/responses')):return self.response(404)
   identifier=uuid.uuid4().hex;holder=queue.Queue();stream=bool(body.get('stream'));headers_sent=False
   with lock:pending[identifier]=holder
   jobs.put(dict(id=identifier,path=self.path,body=body,stream_protocol=2))
   deadline=time.monotonic()+1300;last_write=time.monotonic()
   def chunk(text):
    data=text.encode();self.wfile.write(('%x\r\n'%len(data)).encode()+data+b'\r\n');self.wfile.flush()
   try:
    while time.monotonic()<deadline:
     if self.disconnected():return
     try:packet=holder.get(timeout=1)
     except queue.Empty:
      if stream and headers_sent and time.monotonic()-last_write>=10:chunk(': relay-keep-alive\n\n');last_write=time.monotonic()
      continue
     if 'body' in packet:
      self.response(packet['status'],packet['body'],packet.get('content_type','application/json'));return
     if not headers_sent:
      self.send_response(packet.get('status',200));self.send_header('Content-Type',packet.get('content_type','text/event-stream'));self.send_header('Transfer-Encoding','chunked');self.send_header('Cache-Control','no-cache');self.end_headers();self.wfile.flush();headers_sent=True
     if packet.get('text'):chunk(packet['text']);last_write=time.monotonic()
     if packet.get('done'):
      self.wfile.write(b'0\r\n\r\n');self.wfile.flush();return
    if not headers_sent:self.response(504,'{"error":"Model relay timed out"}')
    else:self.close_connection=True
   except (BrokenPipeError,ConnectionResetError):pass
   finally:
    with lock:pending.pop(identifier,None)
 class Server(ThreadingHTTPServer):daemon_threads=True
 return Server(address,Handler)

if __name__=='__main__':make_server(('0.0.0.0',18811),Path('/tmp/skillsbench-official/relay.key').read_text().strip()).serve_forever()
