"""Expand worker concurrency while the original three workers drain unchanged."""
from pathlib import Path

R=Path('/cpfs01/pnx/power_agent')
source=(R/'scripts/run_skillsbench_retry_round315.py').read_text()
old="""    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1,len(targets))) as pool:
        futures=[pool.submit(prepare_with_retry,name.rsplit('-',1)[0],int(name.rsplit('-',1)[1])) for name in targets]
        for f in futures:f.result()
"""
new="""    legacy=ROOT/'artifacts/qwen36_runtime_repair_round554_20261109'
    def capacity():
        diagnostic=json.loads((legacy/'diagnostic/manifest.json').read_text())['rows']
        # Reserve its worker between diagnostic tasks as well as during inference.
        active=int(any(not r.get('valid') for r in diagnostic))
        full=json.loads((legacy/'full81/manifest.json').read_text())['rows']
        active+=sum(r.get('phase')=='running' for r in full)
        return max(0,MAX_WORKERS_PER_ARM-active)
    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS_PER_ARM) as pool:
        futures={};submitted=set()
        while True:
            for f in list(futures):
                if f.done():f.result();del futures[f]
            available=capacity()-len(futures)
            for name in targets:
                if available<=0:break
                if name in submitted:continue
                futures[pool.submit(prepare_with_retry,name.rsplit('-',1)[0],int(name.rsplit('-',1)[1]))]=name
                submitted.add(name);available-=1
            with base.LOCK:
                STATE.update(worker_capacity=capacity(),submitted_workers=sorted(submitted),active_worker_futures=len(futures))
                checkpoint()
                pending=any(r['phase']=='queued' for r in base.manifest['rows'])
            if not futures and (not pending or len(submitted)==len(targets)):break
            concurrent.futures.wait(futures,timeout=5,return_when=concurrent.futures.FIRST_COMPLETED) if futures else time.sleep(5)
"""
assert source.count(old)==1
source=source.replace(old,new)
exec(compile(source,str(R/'scripts/run_skillsbench_retry_round315.py'),'exec'),globals())
