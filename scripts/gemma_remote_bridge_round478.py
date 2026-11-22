"""Preserve the existing local Gemma URL with a byte-preserving remote bridge."""
import asyncio
async def forward(reader,writer):
 remote_writer=None
 async def pump(source,destination):
  while chunk:=await source.read(65536):
   destination.write(chunk);await destination.drain()
 try:
  remote_reader,remote_writer=await asyncio.open_connection('109.22.128.169',18902)
  tasks=[asyncio.create_task(pump(reader,remote_writer)),asyncio.create_task(pump(remote_reader,writer))]
  done,pending=await asyncio.wait(tasks,return_when=asyncio.FIRST_COMPLETED)
  for task in pending:task.cancel()
  await asyncio.gather(*tasks,return_exceptions=True)
 except (ConnectionError,OSError):pass
 finally:
  writer.close()
  if remote_writer:remote_writer.close()
async def main():
 server=await asyncio.start_server(forward,'127.0.0.1',18902)
 async with server:await server.serve_forever()
if __name__=='__main__':asyncio.run(main())
