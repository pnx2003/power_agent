"""Route supplementary requests to available GLM replicas without restarting serving."""
import asyncio,fcntl,json,os,time
from pathlib import Path

SLOTS=Path('/cpfs01/pnx/power_agent/artifacts/experiment_window_round501_20261102/glm_replica_slots')
SLOTS.mkdir(exist_ok=True)
_cache={}
_guard=asyncio.Lock()

async def physical_balanced(physical,client,path,payload,audit,folder):
    headers={'Authorization':'Bearer '+os.environ['GLM145_API_KEY']}
    lease=None
    while lease is None:
        async with _guard:
            if time.monotonic()-_cache.get('at',0)>.5:
                response=await client.get('http://109.22.128.145:8000/get_load',headers=headers,timeout=10)
                response.raise_for_status()
                _cache.update(at=time.monotonic(),rows=response.json())
            rows=sorted(_cache['rows'],key=lambda r:(r['num_reqs'],r.get('num_tokens',0),r['dp_rank']))
            for row in rows:
                f=(SLOTS/('rank_'+str(row['dp_rank']))).open('a')
                try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:f.close();continue
                lease=f;rank=row['dp_rank'];break
        if lease is None:await asyncio.sleep(.1)
    try:
        routed=dict(payload,data_parallel_rank=rank)
        with (Path(folder)/'replica_routing502.jsonl').open('a') as out:
            out.write(json.dumps(dict(at=time.time(),rank=rank,load_before=row['num_reqs'],path=path))+'\n')
        return await physical(client,path,routed,audit)
    finally:lease.close()
