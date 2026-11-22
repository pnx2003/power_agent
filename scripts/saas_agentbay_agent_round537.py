"""Official SaaS agent with a host Chrome path and public sampler telemetry."""
import contextvars
import functools
import json
import os
import httpx
from saas_bench import agent as official

TASK=contextvars.ContextVar('task537',default='unknown')
PUBLIC=contextvars.ContextVar('public537',default=None)
_Agent=official.Agent
_build=official._build_llm
official.Browser=functools.partial(official.Browser,executable_path='/usr/bin/google-chrome',enable_default_extensions=False)

class Agent(_Agent):
    async def step(self,*args,**kwargs):
        history=getattr(getattr(self,'history',None),'history',[]) or []
        public=dict(task_id=TASK.get(),rollout_id=os.environ.get('SAAS_ROLLOUT_ID','pilot'),step=len(history),actions=[],outputs=[])
        if history:
            last=history[-1]
            model=getattr(last,'model_output',None)
            public['actions']=[x.model_dump(exclude_none=True) for x in (getattr(model,'action',[]) or [])]
            for result in (getattr(last,'result',[]) or []):
                error=getattr(result,'error',None)
                if error and len(error)>200:error=error[:100]+'......'+error[-100:]
                text=getattr(result,'long_term_memory',None) or getattr(result,'extracted_content',None) or ''
                public['outputs'].append(dict(output=text+('\n'+error if error else ''),error=bool(error)))
        token=PUBLIC.set(public)
        try:return await super().step(*args,**kwargs)
        finally:PUBLIC.reset(token)

def build(model):
    llm=_build(model)
    async def telemetry(request):
        public=PUBLIC.get()
        if public is None:return
        body=json.loads(request.content);body['public_feedback537']=public
        data=json.dumps(body,ensure_ascii=False).encode()
        request._content=data
        request.stream=httpx.ByteStream(data)
        request.headers['Content-Length']=str(len(data))
    llm._http_client.event_hooks.setdefault('request',[]).append(telemetry)
    return llm

official.Agent=Agent
official._build_llm=build

async def run_task(task,*args,**kwargs):
    token=TASK.set(task['task_id'])
    try:return await official.run_task(task,*args,**kwargs)
    finally:TASK.reset(token)
