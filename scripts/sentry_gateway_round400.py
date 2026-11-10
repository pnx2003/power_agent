"""Attach paper Sentry to the existing SkillsBench/ClawArena transports.

Run with the same gateway environment as research_sampling_gateway_round326,
and RESEARCH_JOB_FILE pointing to a sentry_paper job. New results only.
"""
import asyncio
import importlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from power_agent.sentry_chat_round400 import SentryChat, validate_tool_calls
from power_agent.sentry_paper_round400 import Playbook
from power_agent.paper_io_round458 import conversation_key

JOB = json.loads(Path(os.environ['RESEARCH_JOB_FILE']).read_text())
gateway = importlib.import_module('scripts.clawarena_paired_proxy_round314'
    if JOB['benchmark'] == 'clawarena' else 'scripts.skillsbench_official_gateway_round310')
transport = gateway.transport if JOB['benchmark'] == 'clawarena' else gateway
core = transport.core
if JOB.get('endpoint'):
    from power_agent.recovery_endpoints_round407 import ready_backends
    transport.ready_backends = lambda: ready_backends(JOB)
original_manager, original_physical = core.manager, core.physical
sessions, locks, spent = {}, {}, {}
book = Playbook(JOB['sentry_playbook_path'])


async def manager(client, body, arm, audit):
    # Conversations may differ within one Claw scenario (including preflights).
    objective = next(m.get('content', '') for m in body['messages'] if m.get('role') == 'user')
    key = conversation_key(JOB,body,audit)
    async with locks.setdefault(key, asyncio.Lock()):
        cap = int(JOB['total_output_budget'])
        spent.setdefault(key, 0)

        async def physical(path, payload, role):
            from power_agent.native_request_slots_round348 import native_request_slot
            backend = transport.backend_context.get()
            async with native_request_slot(backend, JOB['id'] + ':' + audit['reply_id'], spent[key]):
                return await original_physical(client, path, payload,
                    dict(audit, phase=role, sentry_official_author_code=True))

        async def aux(payload, role):
            remaining = cap - spent[key]
            if remaining <= 0:
                raise RuntimeError('Sentry shared output budget exhausted')
            payload = dict(payload, model=core.MODEL, max_tokens=min(4096, remaining))
            result = await physical('/v1/chat/completions', payload, 'sentry_' + role)
            spent[key] += result['usage']['completion_tokens']
            return result

        if key not in sessions:
            sessions[key] = SentryChat(str(objective), body.get('tools', []), book, aux,
                lambda event: core.emit('sentry_paper_round400.jsonl', dict(audit, **event)))
        session = sessions[key]
        # A new HTTP client is opened by the harness on each request.
        session.engine.call = aux
        await session.prepare(body['messages'])
        messages = session.actor_messages(body['messages'])
        while True:
            remaining = cap - spent[key]
            if remaining <= 0:
                raise RuntimeError('Sentry shared output budget exhausted')
            actor_body = dict(body, messages=messages,
                max_tokens=min(int(body.get('max_completion_tokens') or body.get('max_tokens') or 24000), remaining),
                max_completion_tokens=min(int(body.get('max_completion_tokens') or body.get('max_tokens') or 24000), remaining))
            actor_audit = dict(audit, random_draw=0., sampling_policy='fixed_base', sampling_policy_overrides=dict(
                fixed_temperature=.7, fixed_presence=0., fixed_top_p=1., fixed_top_k=-1))
            result = await original_manager(client, actor_body, arm, actor_audit)
            spent[key] += result['usage']['completion_tokens']
            message = result['choices'][0]['message']
            error = validate_tool_calls(message, body.get('tools', []))
            if not error:
                return result
            messages = session.actor_messages(body['messages']) + [dict(role='user',
                content=await session.engine.hard_repair(message, error))]


core.manager = manager

if __name__ == '__main__':
    import uvicorn
    uvicorn.run(gateway.app, host='0.0.0.0' if JOB['benchmark'] == 'skillsbench' else '127.0.0.1',
                port=int(os.environ['RESEARCH_GATEWAY_PORT']), log_level='warning')
