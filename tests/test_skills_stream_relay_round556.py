import asyncio,json,threading,time
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer

import httpx
from scripts.skillsbench_vm_relay_round556 import make_server
from power_agent.skillsbench_stream_relay_round556 import forward

def test_vm_relay_delivers_first_event_before_generation_finishes():
 async def check():
  released=threading.Event()
  class Model(BaseHTTPRequestHandler):
   def log_message(self,*args):pass
   def do_POST(self):
    self.rfile.read(int(self.headers['Content-Length']))
    self.send_response(200);self.send_header('Content-Type','text/event-stream');self.end_headers()
    self.wfile.write(b'data: first\n\n');self.wfile.flush()
    released.wait(5)
    self.wfile.write(b'data: last\n\n');self.wfile.flush()
  vm=make_server(('127.0.0.1',0),'test');model=ThreadingHTTPServer(('127.0.0.1',0),Model)
  for server in [vm,model]:threading.Thread(target=server.serve_forever,daemon=True).start()
  remote=f'http://127.0.0.1:{vm.server_port}';gateway=f'http://127.0.0.1:{model.server_port}'
  try:
   async with httpx.AsyncClient(trust_env=False,timeout=6) as relay,httpx.AsyncClient(trust_env=False,timeout=6) as client,httpx.AsyncClient(trust_env=False,timeout=6) as native:
    async def worker():
     job=(await relay.get(remote+'/rpc/pull',headers={'X-Relay-Key':'test'})).json()
     await forward(relay,native,remote,{'X-Relay-Key':'test'},job,gateway)
    task=asyncio.create_task(worker())
    async with client.stream('POST',remote+'/x/v1/responses',json={'stream':True}) as response:
     lines=response.aiter_lines();first=await asyncio.wait_for(anext(lines),2)
     assert first=='data: first'
     assert not released.is_set()
     released.set();rest=[line async for line in lines];assert 'data: last' in rest
    await task
  finally:
   released.set()
   for server in [vm,model]:server.shutdown();server.server_close()
 asyncio.run(check())

def test_vm_disconnect_cancels_forwarder_before_model_finishes():
 async def check():
  closed=threading.Event()
  class Model(BaseHTTPRequestHandler):
   def log_message(self,*args):pass
   def do_POST(self):
    self.rfile.read(int(self.headers['Content-Length']))
    self.send_response(200);self.send_header('Content-Type','text/event-stream');self.end_headers()
    try:
     for _ in range(100):self.wfile.write(b'data: ongoing\n\n');self.wfile.flush();time.sleep(.05)
    except (BrokenPipeError,ConnectionResetError):closed.set()
  vm=make_server(('127.0.0.1',0),'test');model=ThreadingHTTPServer(('127.0.0.1',0),Model)
  for server in [vm,model]:threading.Thread(target=server.serve_forever,daemon=True).start()
  remote=f'http://127.0.0.1:{vm.server_port}';gateway=f'http://127.0.0.1:{model.server_port}'
  try:
   async with httpx.AsyncClient(trust_env=False,timeout=6) as relay,httpx.AsyncClient(trust_env=False,timeout=6) as client,httpx.AsyncClient(trust_env=False,timeout=6) as native:
    async def worker():
     job=(await relay.get(remote+'/rpc/pull',headers={'X-Relay-Key':'test'})).json()
     await forward(relay,native,remote,{'X-Relay-Key':'test'},job,gateway)
    task=asyncio.create_task(worker())
    async with client.stream('POST',remote+'/x/v1/responses',json={'stream':True}) as response:
     assert await anext(response.aiter_lines())=='data: ongoing'
    await asyncio.wait_for(task,3)
    for _ in range(20):
     if closed.is_set():break
     await asyncio.sleep(.05)
    assert closed.is_set()
  finally:
   for server in [vm,model]:server.shutdown();server.server_close()
 asyncio.run(check())
