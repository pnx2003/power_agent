"""Bounded native load test sharing the production twelve-request admission cap."""
import asyncio
import collections
import datetime
import json
import pathlib
import random
import sys
import time

import httpx

ROOT=pathlib.Path('/cpfs01/pnx/power_agent');sys.path.insert(0,str(ROOT))
from scripts.shared_endpoint_actor_reservations import acquire,release

OUT=ROOT/'artifacts/supplement_priority_round381_20261025/capacity_sustained'
OUT.mkdir(exist_ok=True)
CONFIG=ROOT/'artifacts/progress_confirmation_round375_20261025/supplement_priority_round381.json'
DURATION=120
CONTEXTS=[16384,65536,131072]
RECORDS=[];SAMPLES=[];ABORT=asyncio.Event();START=0.;DEADLINE=0.

def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def save(name,obj):
    tmp=OUT/(name+'.tmp');tmp.write_text(json.dumps(obj,indent=2)+'\n');tmp.replace(OUT/name)

async def request(client,endpoint,index,turn,length,output):
    preparation=time.monotonic()
    def build():
        rng=random.Random(381000+index*1009+turn*100003+sum(map(ord,endpoint)))
        payload=dict(input_ids=rng.choices(range(1000,50000),k=length),sampling_params=dict(temperature=0,max_new_tokens=output,min_new_tokens=output,ignore_eos=True),stream=False)
        return json.dumps(payload,separators=(',',':')).encode()
    content=await asyncio.to_thread(build)
    claim=None;begin=time.monotonic()
    while claim is None and not ABORT.is_set():
        claim=acquire('http://'+endpoint,1,f'capacity381-{endpoint}-{index}-{turn}','capacity-probe381')
        if claim is None:await asyncio.sleep(.05)
    if claim is None:return None
    admitted=time.monotonic()
    row=dict(at=now(),endpoint=endpoint,worker=index,turn=turn,input_tokens=length,requested_output_tokens=output,admission_wait_seconds=admitted-begin)
    try:
        response=await client.post('http://'+endpoint+'/generate',content=content,headers={'Content-Type':'application/json'})
        row['status']=response.status_code
        if response.status_code!=200:
            row['error']=response.text[:500];ABORT.set()
        else:
            data=response.json();meta=data.get('meta_info',{});row.update(output_tokens=meta.get('completion_tokens'),finish_reason=meta.get('finish_reason'))
    except Exception as exc:
        row.update(status=None,error=type(exc).__name__+': '+str(exc)[:150]);ABORT.set()
    finally:
        row['request_seconds']=time.monotonic()-admitted;row['total_seconds']=time.monotonic()-begin
        release(claim['token'],'capacity_probe_complete')
        RECORDS.append(row)
        with (OUT/'capacity_requests.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
    return row

async def worker(client,endpoint,index):
    if not ABORT.is_set():
        await request(client,endpoint,index,0,CONTEXTS[index%len(CONTEXTS)],4096)

async def observe(client,endpoints,done):
    async def one(endpoint):
        try:
            response=await client.get('http://'+endpoint+'/get_load',timeout=15);response.raise_for_status();rows=response.json()
            return dict(endpoint=endpoint,ready=True,running=sum(r.get('num_reqs',0) for r in rows),waiting=sum(r.get('num_waiting_reqs',0) for r in rows))
        except Exception as exc:ABORT.set();return dict(endpoint=endpoint,ready=False,error=type(exc).__name__)
    while not done.is_set():
        rows=await asyncio.gather(*(one(e) for e in endpoints));entry=dict(at=now(),elapsed_seconds=time.monotonic()-START,nodes=rows);SAMPLES.append(entry)
        with (OUT/'capacity_loads.jsonl').open('a') as f:f.write(json.dumps(entry)+'\n')
        save('capacity_status.json',dict(at=now(),phase='running',elapsed_seconds=time.monotonic()-START,requests_completed=len(RECORDS),failures=sum(r.get('status')!=200 for r in RECORDS),current_loads=rows))
        await asyncio.sleep(1)

async def main():
    global START,DEADLINE
    config=json.loads(CONFIG.read_text());endpoints=list(config['endpoint_caps']);config['endpoint_caps']={e:12 for e in endpoints};config.pop('capacity_rollback_reason',None)
    tmp=CONFIG.with_suffix('.tmp');tmp.write_text(json.dumps(config,indent=2)+'\n');tmp.replace(CONFIG)
    START=time.monotonic();DEADLINE=START+DURATION
    done=asyncio.Event()
    async with httpx.AsyncClient(trust_env=False,timeout=httpx.Timeout(240,connect=30,write=60,pool=30),limits=httpx.Limits(max_connections=100,max_keepalive_connections=0)) as client:
        # Verify the native request shape before submitting long contexts.
        for endpoint in endpoints:
            row=await request(client,endpoint,-1,0,128,8)
            if row is None or row.get('status')!=200:break
        observer=httpx.AsyncClient(trust_env=False,timeout=15,limits=httpx.Limits(max_connections=10,max_keepalive_connections=0))
        monitor=asyncio.create_task(observe(observer,endpoints,done))
        if not ABORT.is_set():
            DEADLINE=time.monotonic()+DURATION
            await asyncio.gather(*(worker(client,e,i) for e in endpoints for i in range(12)))
        done.set();await monitor;await observer.aclose()
    summary=[]
    for endpoint in endpoints:
        rows=[r for r in RECORDS if r['endpoint']==endpoint and r['worker']>=0];loads=[n for s in SAMPLES for n in s['nodes'] if n['endpoint']==endpoint]
        successful=[r for r in rows if r.get('status')==200];latencies=sorted(r['request_seconds'] for r in successful)
        consecutive=0;longest=0
        for v in loads:
            consecutive=consecutive+1 if v.get('running',0)>=12 else 0
            longest=max(longest,consecutive)
        summary.append(dict(endpoint=endpoint,longest_consecutive_samples_at12=longest,requests=len(rows),successes=len(successful),errors=len(rows)-len(successful),peak_running=max((v.get('running',0) for v in loads),default=0),samples_at_least12=sum(v.get('running',0)>=12 for v in loads),max_waiting=max((v.get('waiting',0) for v in loads),default=0),p50_seconds=latencies[len(latencies)//2] if latencies else None,p95_seconds=latencies[min(len(latencies)-1,int(len(latencies)*.95))] if latencies else None,input_context_lengths=sorted(set(r['input_tokens'] for r in rows)),output_tokens=sum(r.get('output_tokens') or 0 for r in successful)))
    errors=[r for r in RECORDS if r.get('status')!=200]
    if ABORT.is_set():
        config=json.loads(CONFIG.read_text());config['endpoint_caps']={e:8 for e in config['endpoint_caps']};config['capacity_rollback_reason']='Load-test request failure or unavailable service';save('capacity_rollback.json',config)
        tmp=CONFIG.with_suffix('.tmp');tmp.write_text(json.dumps(config,indent=2)+'\n');tmp.replace(CONFIG)
    result=dict(at=now(),elapsed_seconds=time.monotonic()-START,offered_concurrency_per_node=12,context_lengths=CONTEXTS,output_tokens_per_request=4096,load_mode="One long-output wave of twelve probe contenders per node",nodes=summary,errors=errors,rollback_to8=ABORT.is_set(),all_nodes_reached12=all(r['longest_consecutive_samples_at12']>=10 for r in summary),scope='Five available Qwen3.5 nodes; production traffic and probes share the total cap. Probe outputs excluded from benchmark scores. Input tokens are synthetic unique contexts for memory/prefill load; output quality is not evaluated.')
    save('capacity_result.json',result);save('capacity_status.json',dict(result,phase='failed' if ABORT.is_set() else 'finished'))

if __name__=='__main__':asyncio.run(main())
