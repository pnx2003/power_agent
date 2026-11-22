"""Concurrent scalar ordinary/schema requests preserve reasoning activation."""
import asyncio
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import httpx
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), '/cpfs01/pnx/terminal-bench-2-1']
from research.sampling.power_sampling import render_qwen_chat
from power_agent.structured_action_sampling_round152 import ACTION_SCHEMA
from scripts.shared_endpoint_actor_reservations import acquire, release
from harbor.agents.terminus_2.terminus_json_plain_parser import TerminusJSONPlainParser

ART = ROOT / 'artifacts'
DEST = ART / 'structured_action_transport_round152_20261016'
API = 'http://127.0.0.1:18610/v1'


def save(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


async def main():
    DEST.mkdir(exist_ok=True)
    tokenizer = Tokenizer.from_file('/cpfs01/models/Qwen/Qwen3.5-35B-A3B/tokenizer.json')
    source = json.loads((ART / 'dense_prefix_value_bias_round141_20261016/protocol.json').read_text())
    contexts = []
    for path in sorted({c['source_outcome'] for c in source['cases']})[:3]:
        events = [json.loads(line) for line in (Path(path).parent / 'agent/cumulative_mcmc_events.jsonl').open()]
        root = next(e for e in events if e.get('event') == 'root_snapshot')
        sample = next(e for e in events if e.get('event') == 'sample')
        ids = sample['completion_token_ids']
        if 248069 not in ids:
            raise ValueError('Fixed first reply has no closing marker; do not silently replace the case')
        partial = ids[:max(0, ids.index(248069) - 32)]
        prompt = tokenizer.encode(render_qwen_chat(root['initial_messages'] + [dict(role='user', content=sample['input_prompt'])]), add_special_tokens=False).ids
        contexts.append(dict(outcome=path, sample_id=sample['sample_id'], input_ids=prompt + partial,
                             carried_historical_thinking_tokens=len(partial)))
    protocol = dict(registered_at=datetime.now(timezone.utc).isoformat(), contexts=contexts,
                    selection='First3 sorted historical outcome paths; first native reply, thinking prefix stopping32tokens before its original natural close. No reward-based selection.',
                    diagnostic_output_cap=1024, formal_reply_cap_unchanged=80000, schema=ACTION_SCHEMA,
                    scope='Conditional transport probe on disclosed historical thought INPUT, not three new task runs or an efficacy test.')
    protocol_path = DEST / 'protocol.json'
    if protocol_path.exists():
        previous = json.loads(protocol_path.read_text())
        if not (DEST / 'protocol_before_scalar_transport.json').exists():
            save(DEST / 'protocol_before_scalar_transport.json', previous)
        protocol = previous
        contexts = protocol['contexts']
    protocol['transport'] = 'Two concurrent scalar POSTs on a reused HTTP client; preserve per-request require_reasoning, allow server scheduling/batching.'
    protocol['batch_transport_issue'] = 'GenerateReqInput.__getitem__ omits require_reasoning. The retained first batch produced constrained JSON without a thinking-close marker despite require_reasoning=True.'
    save(DEST / 'protocol.json', protocol)
    claim = None
    while claim is None:
        claim = acquire(API, 1, 'structured-action-transport-round152', 'structured-transport')
        if claim is None:
            await asyncio.sleep(3)
    state_path = DEST / 'state.json'
    previous_state = json.loads(state_path.read_text()) if state_path.exists() else {}
    if previous_state.get('phase') == 'error' and not (DEST / 'failed_batch_attempt.json').exists():
        save(DEST / 'failed_batch_attempt.json', previous_state)
    costs = previous_state.get('costs') or dict(requests=0, responses=0, known_input_tokens=0, known_output_tokens=0)
    state = dict(pid=__import__('os').getpid(), phase='running', costs=costs)
    save(DEST / 'state.json', state)
    records = []
    try:
        async with httpx.AsyncClient(trust_env=False, timeout=180.) as client:
            for index, context in enumerate(contexts):
                params = dict(max_new_tokens=1024, temperature=1., top_p=1., top_k=-1,
                              sampling_seed=2026106101, stop_token_ids=[248044, 248046])
                async def scalar(arm, sampling):
                    payload = dict(input_ids=context['input_ids'], require_reasoning=True,
                                   sampling_params=sampling, return_logprob=True, logprob_start_len=-1,
                                   top_logprobs_num=8)
                    with (DEST / 'physical-rpc.jsonl').open('a') as stream:
                        stream.write(json.dumps(dict(event='request', case=index, arm=arm, payload=payload)) + '\n')
                    costs['requests'] += 1
                    save(DEST / 'state.json', state)
                    response = await client.post(API.removesuffix('/v1') + '/generate', json=payload)
                    response.raise_for_status()
                    row = response.json()
                    costs['responses'] += 1
                    costs['known_input_tokens'] += row['meta_info']['prompt_tokens']
                    costs['known_output_tokens'] += row['meta_info']['completion_tokens']
                    with (DEST / 'physical-rpc.jsonl').open('a') as stream:
                        stream.write(json.dumps(dict(event='response', case=index, arm=arm, row=row)) + '\n')
                    save(DEST / 'state.json', state)
                    return row
                rows = await asyncio.gather(scalar('ordinary', params),
                                            scalar('schema', dict(params, json_schema=json.dumps(ACTION_SCHEMA))),
                                            return_exceptions=True)
                for row in rows:
                    if isinstance(row, BaseException):
                        raise row
                normal, constrained = rows
                a = [r[1] for r in normal['meta_info']['output_token_logprobs']]
                b = [r[1] for r in constrained['meta_info']['output_token_logprobs']]
                close_a, close_b = a.index(248069), b.index(248069)
                same_thinking = a[:close_a + 1] == b[:close_b + 1]
                text = tokenizer.decode(b, skip_special_tokens=False).split('</think>', 1)[1]
                text = text.replace('<|im_end|>', '').replace('<|endoftext|>', '').strip()
                body = json.loads(text)
                parsed = TerminusJSONPlainParser().parse_response(text)
                required = all(k in body for k in ['analysis', 'plan', 'commands'])
                closed = constrained['meta_info']['finish_reason']['type'] == 'stop'
                if not same_thinking or parsed.error or not required or not closed:
                    raise ValueError(('Thinking/grammar transport check failed', index, same_thinking, parsed.error, required, closed))
                pre_errors = []
                for lp_a, lp_b in zip(normal['meta_info']['output_token_logprobs'][:close_a + 1],
                                      constrained['meta_info']['output_token_logprobs'][:close_b + 1], strict=True):
                    pre_errors.append(abs(lp_a[0] - lp_b[0]))
                top_a = {r[1]: r[0] for r in normal['meta_info']['output_top_logprobs'][close_a + 1]}
                top_b = {r[1]: r[0] for r in constrained['meta_info']['output_top_logprobs'][close_b + 1]}
                shifts = [top_b[token] - top_a[token] for token in top_a.keys() & top_b.keys()]
                records.append(dict(case=index, same_thinking_prefix=True, natural_close_offset=close_b,
                                    max_thinking_logprob_difference=max(pre_errors, default=0.), schema_complete=True,
                                    parser_error=parsed.error, commands=len(parsed.commands),
                                    shared_first_body_top_tokens=len(shifts),
                                    post_mask_logprob_shift_range=max(shifts) - min(shifts) if shifts else None,
                                    constrained_output_tokens=len(b), ordinary_output_tokens=len(a)))
            health = await client.get(API.removesuffix('/v1') + '/health')
            health.raise_for_status()
        result = dict(at=datetime.now(timezone.utc).isoformat(), complete=True, cases=records, costs=costs,
                      concurrent_scalar_requests_work=True, natural_thinking_preserved=True,
                      scope=protocol['scope'], actual_task_gain_verified=False)
        save(DEST / 'proof.json', result)
        state.update(phase='complete', cases=len(records))
        save(DEST / 'state.json', state)
        print(json.dumps(result, indent=2))
    except BaseException as error:
        state.update(phase='error', error=dict(type=type(error).__name__, message=str(error)))
        save(DEST / 'state.json', state)
        raise
    finally:
        release(claim['token'], 'structured_transport_finished')


if __name__ == '__main__':
    asyncio.run(main())
