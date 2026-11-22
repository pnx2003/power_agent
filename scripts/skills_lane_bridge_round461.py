"""Expose existing capped request lanes to distributed experiment coordinators."""
import asyncio
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
async def main():
    lanes=json.loads((ROOT/'artifacts/paper_skills_round458_20261101/allocation.json').read_text())['lanes']
    async def connect(reader,writer,target):
        remote_reader,remote_writer=await asyncio.open_connection('127.0.0.1',target)
        async def pump(source,destination):
            try:
                while chunk:=await source.read(65536):
                    destination.write(chunk);await destination.drain()
            finally:destination.close()
        try:await asyncio.gather(pump(reader,remote_writer),pump(remote_reader,writer))
        except (ConnectionError,OSError):pass
    servers=[]
    for lane in lanes:
        if lane['lane'] not in ['skills','skills36']:continue
        target=lane['port'];port=31800+(target-30800)
        servers.append(await asyncio.start_server(lambda r,w,t=target:connect(r,w,t),'0.0.0.0',port))
    await asyncio.gather(*(s.serve_forever() for s in servers))
if __name__=='__main__':asyncio.run(main())
