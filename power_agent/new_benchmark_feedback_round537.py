"""Read mini-swe's public exit status without changing model-facing history."""
import copy
import contextvars
import json
import re
from fastapi import Request

EXIT = re.compile(r'<returncode>\s*(-?\d+)\s*</returncode>')
PUBLIC = contextvars.ContextVar('new_benchmark_public_feedback537', default=None)

class Adapter:
    def __init__(self, controller, mode='mini'):
        self.controller = controller
        self.mode = mode

    def plan(self, messages):
        if self.mode == 'saas':
            public=PUBLIC.get() or {}
            observed=[dict(role='user',content='SaaS-Bench task '+str(public.get('task_id','unknown'))+' rollout '+str(public.get('rollout_id','pilot')))]
            if public.get('outputs'):
                identifier='step-'+str(public['step'])
                action=json.dumps(public.get('actions',[]),ensure_ascii=False,sort_keys=True)
                output='\n'.join(str(row.get('output','')) for row in public['outputs'])
                observed.extend([dict(role='assistant',content='',tool_calls=[dict(id=identifier,type='function',function=dict(name='browser_actions',arguments=action))]),
                    dict(role='tool',tool_call_id=identifier,content=output,is_error=any(row.get('error') for row in public['outputs']))])
            return self.controller.plan(observed)
        observed = copy.deepcopy(messages)
        for message in observed:
            if message.get('role') != 'tool':
                continue
            content = message.get('content', '')
            if isinstance(content, str):
                codes = EXIT.findall(content)
                if any(int(code) != 0 for code in codes):
                    message['is_error'] = True
        return self.controller.plan(observed)

def install_routes(app,core):
    """Keep judge inference fixed and transport actor-only public metadata."""
    original=core.manager
    async def manager(client,body,arm,audit):
        token=PUBLIC.set(body.get('public_feedback537'))
        try:return await original(client,body,arm,audit)
        finally:PUBLIC.reset(token)
    core.manager=manager
    @app.post('/fixed-judge/v1/chat/completions')
    async def judge(request:Request):
        import httpx,uuid
        body=await request.json()
        audit=dict(arm='base',role='pool',scenario='fixed-judge',reply_id=uuid.uuid4().hex)
        async with httpx.AsyncClient(trust_env=False,timeout=600) as client:
            return await core.physical(client,'/v1/chat/completions',body,audit)
