"""Frozen official AutomationBench gateway, isolated to baseline request lanes."""
import asyncio
import fcntl
import json
import os
from pathlib import Path
import sys

ROOT=Path('/cpfs01/pnx/power_agent')
RUN=ROOT/'artifacts/automationbench_search_round468_20261101'
SOURCE=RUN/'source/gateway_source'
sys.path.insert(0,str(SOURCE))
import scripts,power_agent
scripts.__path__=[str(SOURCE/'scripts'),*scripts.__path__]
power_agent.__path__=[str(SOURCE/'power_agent'),*power_agent.__path__]
from scripts import research_sampling_gateway_round326 as gateway

inventory=json.loads((RUN/'inventory.json').read_text())
names={x['user']:x['name'] for x in inventory['tasks']}
parent=gateway.core.manager


async def identified(client,body,arm,audit):
    user=next(m['content'] for m in body['messages'] if m['role']=='user')
    if isinstance(user,list):user=''.join(p.get('text','') for p in user)
    return await parent(client,body,arm,dict(audit,scenario=names[user],
        evaluation_benchmark='automationbench',adapter='official_native_round468'))


gateway.core.manager=identified
if gateway.JOB.get('automation468'):
    from power_agent.automationbench_feedback_round468 import Adapter
    gateway.progress_adapter=Adapter(gateway.JOB['automation468'])
elif gateway.JOB.get('automation_adaptation')=='cool_anchor442':
    from power_agent.automationbench_adaptation_round442 import install
    install(gateway)

original_physical=gateway.core.physical


async def capped(client,path,payload,audit):
    # User allocation: up to12 Automation calls per Qwen3.5 host.
    # Direct native endpoints avoid the legacy six-request baseline bridge.
    endpoints={'local':'http://109.22.117.207:18600',
        **{h:f'http://109.22.128.{h}:18600' for h in ['168','169','153','155','140','154','141']}}
    hosts=list(endpoints)
    import random
    random.Random(audit.get('native_seed',0)).shuffle(hosts)
    while True:
        host_slot=None
        for host in hosts:
            for slot in range(12):
                stream=(RUN/'request_slots'/f'host_{host}_{slot}').open('a')
                try:fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:stream.close();continue
                host_slot=stream;break
            if host_slot is not None:break
        if host_slot is not None:break
        await asyncio.sleep(.1)
    endpoint=endpoints[host]
    token=gateway.transport.backend_context.set(endpoint)
    while True:
        selected=None
        for index in range(96):
            lock=(RUN/'request_slots'/str(index)).open('a')
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:lock.close();continue
            selected=lock;break
        if selected is not None:break
        await asyncio.sleep(.1)
    try:return await original_physical(client,path,payload,audit)
    finally:
        selected.close()
        host_slot.close()
        gateway.transport.backend_context.reset(token)


gateway.core.physical=capped
if __name__=='__main__':
    import uvicorn
    uvicorn.run(gateway.gateway.app,host='127.0.0.1',port=int(os.environ['RESEARCH_GATEWAY_PORT']),log_level='warning')
