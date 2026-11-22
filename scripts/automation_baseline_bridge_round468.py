"""Expose existing baseline-only capped lanes to the Automation CPU controller."""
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
                while data:=await source.read(65536):
                    destination.write(data);await destination.drain()
            finally:destination.close()
        try:await asyncio.gather(pump(reader,remote_writer),pump(remote_reader,writer))
        except (ConnectionError,OSError):pass
    servers=[]
    for lane in lanes:
        if lane['lane']!='baseline':continue
        target=lane['port'];port=28400+target-30800
        servers.append(await asyncio.start_server(lambda r,w,t=target:connect(r,w,t),'0.0.0.0',port))
    await asyncio.gather(*(s.serve_forever() for s in servers))


if __name__=='__main__':asyncio.run(main())
