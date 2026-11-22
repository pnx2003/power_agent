"""Real model/tool round trips and compaction checks before official smoke runs."""
import asyncio
import json
from pathlib import Path
import sys
import tempfile
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.queue_skills_tuning_round416 import read,write
RUN=ROOT/'artifacts/paper_skills_round458_20261101'


async def main():
    import httpx
    from power_agent.sentry_chat_round400 import SentryChat
    from power_agent.sentry_paper_round400 import Playbook
    from power_agent.sentinel_author_round401 import Sentinel
    from power_agent.gwa_author_round401 import GWA
    from power_agent.paper_io_round458 import action_schema
    from jsonschema import validate
    lane=next(l for l in read(RUN/'allocation.json')['lanes'] if l['lane']=='baseline')
    destination=RUN/'baseline/validation';destination.mkdir(parents=True,exist_ok=True)
    events=[];calls=[]
    async with httpx.AsyncClient(trust_env=False,timeout=600.) as client:
        async def call(payload,component):
            payload=dict(payload,model='Qwen/Qwen3.5-35B-A3B',seed=458)
            response=await client.post(lane['endpoint']+'/v1/chat/completions',json=payload)
            response.raise_for_status();data=response.json();calls.append(dict(component=component,usage=data.get('usage')))
            return data
        tools=[dict(type='function',function=dict(name='Read',description='Read a real file.',parameters=dict(type='object',
            properties=dict(path=dict(type='string')),required=['path'])))]
        with tempfile.TemporaryDirectory() as tmp:
            history=[dict(role='user',content='Inspect the provided files and report their contents.')]
            for i in range(4):
                path=Path(tmp)/f'file{i}.txt';path.write_text(f'Observed file {i}: value={i+7}\n')
                history.extend([dict(role='assistant',tool_calls=[dict(id=f'validation458-{i}',type='function',
                    function=dict(name='Read',arguments=json.dumps(dict(path=str(path)))))]),
                    dict(role='tool',tool_call_id=f'validation458-{i}',content=path.read_text())])
            for policy in ['sentry_author','sentinel_author','gwa_author']:
                target=destination/(policy+'_adapter.json')
                if read(target).get('passed'):continue
                start=time.time();before=len(calls);before_events=len(events)
                try:
                    if policy=='sentry_author':
                        agent=SentryChat('Inspect files',tools,Playbook(destination/'sentry_validation_book.json'),call,events.append)
                        await agent.prepare(history[:-2])
                        await agent.prepare([history[0]]+history[-4:])
                        assert agent.observed==4 and agent.history.restorations==1
                        actual=agent.actor_messages(history)
                        assert [m.get('tool_call_id') for m in actual if m.get('role')=='tool']==[f'validation458-{i}' for i in range(4)]
                        await agent.engine.finalize()
                    elif policy=='sentinel_author':
                        agent=Sentinel(ROOT/'artifacts/paper_baselines_round402_20261027/calibration/skillsbench/monitor.pkl','Inspect files',events.append)
                        await asyncio.to_thread(agent.prepare,history[:-2])
                        await asyncio.to_thread(agent.prepare,[history[0]]+history[-4:])
                        assert agent.seen==4 and agent.history.restorations==1
                    else:
                        schema=action_schema(tools)
                        agent=GWA(directory=destination/'gwa_memory',model='Qwen/Qwen3.5-35B-A3B',
                            embedding_url='http://127.0.0.1:19851/v1',call=call,emit=events.append,action_schema=schema)
                        import base64,io
                        from PIL import Image
                        image=io.BytesIO();Image.new('RGB',(32,32),'white').save(image,format='PNG')
                        agent.image_data=['data:image/png;base64,'+base64.b64encode(image.getvalue()).decode()]
                        await asyncio.to_thread(agent.engine.workspace.ltm.embed,['embedding preflight'])
                        path=Path(tmp)/'file0.txt'
                        result=await agent.respond(json.dumps(dict(messages=[dict(role='user',
                            content=f'Use the Read tool on {path}. The host will execute the tool and return its result. Do not invent file contents.')],
                            available_tools=tools,required_action_schema=schema)))
                        value=json.loads(result);validate(value,schema)
                        assert value['tool_calls'],'No environment action produced by the response node'
                    write(target,dict(at=time.time(),passed=True,seconds=time.time()-start,
                        calls=calls[before:],components=[e.get('component') for e in events[before_events:]],
                        real_public_file_observations=True,hidden_verifier_used=False))
                    print('ADAPTER PASSED',policy,flush=True)
                except Exception as error:
                    write(target,dict(at=time.time(),passed=False,error=repr(error),calls=calls[before:]))
                    print('ADAPTER FAILED',policy,repr(error),flush=True)


if __name__=='__main__':asyncio.run(main())
