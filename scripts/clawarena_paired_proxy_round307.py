"""Local paired ClawArena gateway: identical transport; dynamic sampling for manager only."""
import asyncio
import copy
import json
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from transformers import AutoTokenizer
import uvicorn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
# Same pure stage function as hybrid_length_feedback_round295; avoid Harbor dependencies.
BOUNDARY=8192
def stage_parameters(mode,recovery,thinking,prefix_tokens):
    if recovery and (thinking or mode=='hybrid_full15'):
        return dict(temperature=1.,top_p=.95,top_k=20,presence_penalty=.5 if mode=='hybrid_thought05' else 1.5)
    native=thinking and prefix_tokens>=BOUNDARY
    return dict(temperature=1. if native else .6,top_p=1. if native else .95,
        top_k=-1 if native else 20,presence_penalty=0.)
from power_agent.screen_feedback_signal_round167 import ERROR_LINE
from power_agent.chat_template_ids_round355 import chat_template_ids
from sglang.srt.entrypoints.openai.protocol import Tool
from sglang.srt.function_call.function_call_parser import FunctionCallParser
from sglang.srt.parser.reasoning_parser import ReasoningParser

DEST = ROOT / 'artifacts/clawarena_team_paired_round307_20261019'
MODEL = 'Qwen/Qwen3.5-35B-A3B'
BACKEND = 'http://127.0.0.1:18610'
TOKENIZER = AutoTokenizer.from_pretrained('/cpfs01/models/Qwen/Qwen3.5-35B-A3B', trust_remote_code=True)
THINK_END = TOKENIZER.encode('</think>', add_special_tokens=False)[0]
EOS = [248046, 248044]
ARMS = ('base', 'thought05')
LIMITS = {arm: asyncio.Semaphore(4) for arm in ARMS}
ACTIVE = dict.fromkeys(ARMS, 0)
PEAK = dict.fromkeys(ARMS, 0)
SCENARIOS = [x['scenario_id'] for x in json.loads((DEST/'inventory.json').read_text()) if x['status']=='queued']
app = FastAPI()


def stamp():
    return datetime.now(timezone.utc).isoformat()


def emit(filename, record):
    with (DEST/filename).open('a') as stream:
        stream.write(json.dumps(dict(at=stamp(), **record), ensure_ascii=False)+'\n')


def tool_error(messages):
    last = max((i for i,m in enumerate(messages) if m.get('role')=='assistant'), default=-1)
    def strings(value):
        if isinstance(value, str):
            yield value
            try:
                parsed = json.loads(value)
            except (ValueError, TypeError):
                return
            if isinstance(parsed, (dict, list)):
                yield from strings(parsed)
        elif isinstance(value, dict):
            for v in value.values():
                yield from strings(v)
        elif isinstance(value, list):
            for v in value:
                yield from strings(v)
    matches = []
    for msg in messages[last+1:]:
        if msg.get('role') != 'tool':
            continue
        for value in strings(msg.get('content', '')):
            match = ERROR_LINE.search(value)
            if match:
                matches.append(value[match.start():match.start()+500])
    return matches


async def physical(client, path, payload, audit):
    started = time.monotonic()
    backend = audit.get('backend', BACKEND)
    try:
        response = await client.post(backend+path, json=payload)
        data = response.json()
    except (httpx.TransportError, ValueError) as exc:
        emit('physical_calls.jsonl', dict(**audit, endpoint=backend+path,
             status=None, error=repr(exc), seconds=time.monotonic()-started))
        raise
    usage = data.get('usage')
    if path == '/generate':
        meta = data.get('meta_info', {})
        usage = dict(prompt_tokens=meta.get('prompt_tokens', 0), completion_tokens=meta.get('completion_tokens', 0),
                     prompt_tokens_details=dict(cached_tokens=meta.get('cached_tokens', 0)))
    emit('physical_calls.jsonl', dict(**audit, endpoint=backend+path, status=response.status_code,
         usage=usage, seconds=time.monotonic()-started,
         error=data if response.is_error else None))
    response.raise_for_status()
    return data


async def manager(client, body, arm, audit):
    # Opt-in research controls. Existing evaluations keep their original path.
    policy = None
    feedback_plan=audit.get('progress_plan')
    phase_profile=audit.get('phase_profile')
    if feedback_plan is not None:
        from power_agent.clawarena_progress_round371 import progress_plan
    elif phase_profile is not None:
        from power_agent.phase_profile_round367 import phase_plan
    elif audit.get('sampling_policy'):
        from power_agent.research_sampling_round326 import policy_for, recovery_for, stage_plan
        policy = policy_for(audit['sampling_policy'], audit.get('sampling_policy_overrides'))
    messages = copy.deepcopy(body['messages'])
    # SGLang's chat endpoint performs the same JSON-to-mapping normalization.
    for message in messages:
        for call in message.get('tool_calls') or []:
            arguments = call['function'].get('arguments')
            if isinstance(arguments, str):
                call['function']['arguments'] = json.loads(arguments)
    tools = body.get('tools') or []
    prefix = chat_template_ids(TOKENIZER, messages, tools=tools or None,
                 add_generation_prompt=True, enable_thinking=True)
    errors = tool_error(messages) if arm=='thought05' or policy is not None else []
    recovery = bool(errors)
    if feedback_plan is not None:
        recovery=bool(feedback_plan['state']['active'])
    elif phase_profile is not None:
        recovery=False
    elif policy is not None:
        recovery = recovery_for(policy, errors, audit['random_draw'])
    requested_cap = int(body.get('max_completion_tokens', body.get('max_tokens', 24000)))
    cap = min(requested_cap, 262144-len(prefix)-1)
    if cap <= 0:
        raise ValueError('Input history exceeds the model context window; agent compaction is required')
    if cap != requested_cap:
        emit('context_budget.jsonl', dict(**audit, input_tokens=len(prefix),
             requested_output_tokens=requested_cap, output_tokens=cap, context_length=262144))
    generated = []
    stages = []
    input_total = output_total = cached_total = 0
    reply_input = reply_cached = None
    finish = 'length'
    while len(generated) < cap:
        thinking = THINK_END not in generated
        if feedback_plan is not None:
            params,stage,requested,stop_thinking=progress_plan(feedback_plan,thinking,cap-len(generated))
            stops=EOS+([THINK_END] if stop_thinking else [])
        elif phase_profile is not None:
            params,stage,requested,stop_thinking=phase_plan(phase_profile,thinking,cap-len(generated))
            stops=EOS+([THINK_END] if stop_thinking else [])
        elif policy is not None:
            params, stage, requested, stop_thinking = stage_plan(
                policy, recovery, thinking, len(generated), cap-len(generated))
            stops = EOS+([THINK_END] if stop_thinking else [])
        elif arm=='base':
            params = dict(temperature=.6, top_p=.95, top_k=20, presence_penalty=0.)
            stage = 'fixed_base'
            requested = cap-len(generated)
            stops = EOS
        else:
            params = stage_parameters('hybrid_thought05', recovery, thinking, len(generated))
            short = thinking and not recovery and len(generated)<8192
            requested = min(cap-len(generated), 8192-len(generated)) if short else cap-len(generated)
            stage = 'recovery_thought' if thinking and recovery else 'short_thought' if short else 'long_thought' if thinking else 'action'
            stops = EOS+([THINK_END] if thinking else [])
        sampling = dict(**params, max_new_tokens=requested, stop_token_ids=stops,
                        skip_special_tokens=False, no_stop_trim=True, repetition_penalty=1., min_p=0.)
        if 'native_seed' in audit:
            sampling['sampling_seed'] = (audit['native_seed']+len(stages)) % 2147483647
        payload = dict(input_ids=prefix+generated, sampling_params=sampling,
                       return_logprob=True, return_text_in_logprobs=False,
                       logprob_start_len=len(prefix+generated)-1, top_logprobs_num=0)
        data = await physical(client, '/generate', payload, dict(**audit, phase=stage, parameters=params))
        meta = data['meta_info']
        ids = [int(row[1]) for row in meta['output_token_logprobs']]
        generated.extend(ids)
        input_total += meta.get('prompt_tokens', 0)
        output_total += meta.get('completion_tokens', len(ids))
        cached_total += meta.get('cached_tokens', 0)
        if reply_input is None:
            reply_input = meta.get('prompt_tokens', len(prefix))
            reply_cached = meta.get('cached_tokens', 0)
        reason = (meta.get('finish_reason') or {}).get('type')
        closed = bool(ids and ids[-1]==THINK_END)
        record = dict(phase=stage, parameters=params, requested_tokens=requested,
                      returned_tokens=len(ids), natural_thought_close=closed, prefix_reply_tokens=len(generated)-len(ids))
        stages.append(record)
        if any(token in EOS for token in ids):
            finish = 'stop'
            break
        if (policy is not None and policy.fixed_temperature is not None) or (policy is None and arm=='base'):
            finish = 'length' if reason=='length' else 'stop'
            break
        if thinking and closed:
            continue
        if stage=='short_thought' and reason=='length' and len(ids)==requested:
            continue
        finish = 'length' if reason=='length' else 'stop'
        break
    raw = TOKENIZER.decode([token for token in generated if token not in EOS], skip_special_tokens=False)
    reasoning, text = ReasoningParser(model_type='qwen3', force_reasoning=True).parse_non_stream(raw)
    text = text or ''
    calls = []
    if tools:
        parser = FunctionCallParser([Tool.model_validate(t) for t in tools], 'qwen3_coder')
        if parser.has_tool_call(text):
            text, parsed = parser.parse_non_stream(text)
            calls = [dict(id='call_'+uuid.uuid4().hex[:20], type='function',
                          function=dict(name=c.name, arguments=c.parameters)) for c in parsed]
    # Continuations submit the same prompt again. The agent needs the size of
    # this logical reply for context accounting; physical work remains in the
    # per-request journal and the separate physical usage below.
    usage = dict(prompt_tokens=reply_input, completion_tokens=output_total,
                 total_tokens=reply_input+output_total,
                 prompt_tokens_details=dict(cached_tokens=reply_cached))
    emit('sampling_stages.jsonl', dict(**audit, recovery=recovery, public_error_matches=errors,
         stages=stages, generated_tokens=len(generated), tool_calls=len(calls),
         natural_thought_close=THINK_END in generated, logical_usage=usage,
         physical_usage=dict(prompt_tokens=input_total, completion_tokens=output_total,
                             cached_tokens=cached_total)))
    return dict(id='chatcmpl-'+uuid.uuid4().hex, object='chat.completion', created=int(time.time()), model=MODEL,
         choices=[dict(index=0, message=dict(role='assistant', content=text or None,
                      reasoning_content=reasoning, tool_calls=calls or None),
                      finish_reason='tool_calls' if calls else finish)], usage=usage)


@app.get('/health')
async def health():
    return dict(status='ok', active=ACTIVE, peak=PEAK, cap_per_arm=4, local_only=True)


@app.post('/{arm}/{role}/v1/chat/completions')
async def chat(arm: str, role: str, request: Request):
    if arm not in ARMS or role not in ('main', 'pool'):
        return JSONResponse(dict(error='Unknown experiment arm or role'), status_code=404)
    body = await request.json()
    serialized = json.dumps(body['messages'], ensure_ascii=False)
    scenario = next((sid for sid in SCENARIOS if sid in serialized), None)
    audit = dict(arm=arm, role=role, scenario=scenario, reply_id=uuid.uuid4().hex)
    async with LIMITS[arm]:
        ACTIVE[arm] += 1
        PEAK[arm] = max(PEAK[arm], ACTIVE[arm])
        try:
            async with httpx.AsyncClient(trust_env=False, timeout=1200.) as client:
                if role=='main':
                    data = await manager(client, body, arm, audit)
                else:
                    body.update(temperature=.6, top_p=.95, top_k=20, presence_penalty=0.)
                    data = await physical(client, '/v1/chat/completions', body, dict(**audit, phase='fixed_worker'))
            return JSONResponse(data)
        except httpx.HTTPStatusError as exc:
            return JSONResponse(dict(error=exc.response.text), status_code=exc.response.status_code)
        except Exception as exc:
            emit('gateway_errors.jsonl', dict(**audit, error=repr(exc)))
            raise
        finally:
            ACTIVE[arm] -= 1

if __name__=='__main__':
    uvicorn.run(app, host='127.0.0.1', port=18722, log_level='warning')
