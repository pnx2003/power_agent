"""Small remote148 single-prefix chunk transport check, not a task trial."""
import asyncio
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import httpx
from tokenizers import Tokenizer

ROOT = Path('/cpfs01/pnx/power_agent')
sys.path[:0] = [str(ROOT), '/cpfs01/pnx/terminal-bench-2-1']
from power_agent.loop_aware_recipe_round183 import LoopAwareRecipeLLM
from research.sampling.power_sampling import _Usage
from scripts.shared_endpoint_actor_reservations import acquire, release

DEST = ROOT/'artifacts/loop_aware_recipe_round183_20261016'
API = 'http://109.22.128.148:18600/v1'
CHUNK_SIZE = 16
REPLY_CAP = 48


def save(name, value):
    (DEST/name).write_text(json.dumps(value, indent=2)+'\n')


async def main():
    registration = DEST/'transport_registration.json'
    if registration.exists():
        raise RuntimeError('Transport already registered; inspect its outcome before further calls')
    tokenizer = Tokenizer.from_file('/cpfs01/models/Qwen/Qwen3.5-35B-A3B/tokenizer.json')
    original = json.loads((ROOT/'artifacts/structured_action_transport_round152_20261016/protocol.json').read_text())['contexts'][0]
    prefixes = [original['input_ids'], original['input_ids']+tokenizer.encode(
        '</think>\n{"analysis":"transport check","plan":"no commands","commands":[],"task_complete":',
        add_special_tokens=False).ids]
    save('transport_registration.json', dict(at=datetime.now(timezone.utc).isoformat(),
         endpoint=API, cases=['open thought','already closed thought and partial action'],
         diagnostic_chunk_size=CHUNK_SIZE, diagnostic_reply_cap=REPLY_CAP,
         max_requests=2*((REPLY_CAP+CHUNK_SIZE-1)//CHUNK_SIZE),
         max_output_tokens=2*REPLY_CAP, production_rule_chunk_size=1024,
         formal_task_calls=0, environment_calls=0, task_gain_proven=False))
    claim = None
    while claim is None:
        claim = acquire(API, 1, 'loop-recipe-transport-round183', 'recipe-transport')
        if claim is None:
            await asyncio.sleep(3)
    costs = dict(requests=0,responses=0,known_input_tokens=0,known_output_tokens=0)
    records = []
    try:
        async with httpx.AsyncClient(trust_env=False,timeout=180.) as client:
            for index, prefix in enumerate(prefixes):
                model = object.__new__(LoopAwareRecipeLLM)
                model.enable_code_recipe = model.loop_intervention_enabled = True
                model.loop_chunk_size = CHUNK_SIZE
                model.loop_think_end_id = 248069
                model.loop_decisions = []
                model.loop_emit = lambda r: None
                model.recipe_records = []
                model.recipe_emit = lambda r: None
                charges, accumulated, requests = [], [], []
                model.returned_budget = SimpleNamespace(allowance=lambda n:n,charge=charges.append)
                model.stop_token_ids = [248044,248046]

                async def generate(payload):
                    assert payload['input_ids'] == prefix+accumulated
                    requests.append(payload)
                    costs['requests'] += 1
                    save('transport_state.json',dict(phase='running',costs=costs))
                    response = await client.post(API.removesuffix('/v1')+'/generate',json=payload)
                    response.raise_for_status()
                    row = response.json()
                    costs['responses'] += 1
                    meta = row['meta_info']
                    costs['known_input_tokens'] += meta['prompt_tokens']
                    costs['known_output_tokens'] += meta['completion_tokens']
                    accumulated.extend(int(t[1]) for t in meta['output_token_logprobs'])
                    with (DEST/'transport_physical_rpc.jsonl').open('a') as stream:
                        stream.write(json.dumps(dict(case=index,payload=payload,response=row))+'\n')
                    return row

                model._post_generate = generate
                ids, target, q, stopped = await model._generate_suffix_at_temperature(prefix,REPLY_CAP,_Usage(),.6)
                assert ids == accumulated and len(ids) == sum(charges)
                assert len(ids) == len(target) and target == q
                assert all(value <= 1e-5 for value in q)
                assert len(requests) <= (REPLY_CAP+CHUNK_SIZE-1)//CHUNK_SIZE and len(ids) <= REPLY_CAP
                records.append(dict(case=index,requests=len(requests),returned_tokens=len(ids),
                    all_tokens_retained=True,all_prefixes_extend_same_path=True,stopped=stopped,
                    generated_think_open_tokens=ids.count(248068),
                    completion_token_ids=ids, base_logprobs=target, proposal_logprobs=q,
                    decisions=model.loop_decisions,actual_density_records=model.recipe_records))
        save('transport_result.json',dict(at=datetime.now(timezone.utc).isoformat(),
             complete=True,costs=costs,cases=records,formal_task_calls=0,environment_calls=0,
             scope='Actual scalar transport and score aggregation only. This small diagnostic does not test loop recovery or task gain.'))
        save('transport_state.json',dict(phase='terminal',costs=costs))
        print(json.dumps(dict(complete=True,costs=costs)))
    except BaseException as error:
        save('transport_state.json',dict(phase='error',error=repr(error),costs=costs))
        raise
    finally:
        release(claim['token'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dest',type=Path,default=DEST)
    parser.add_argument('--chunk-size',type=int,default=CHUNK_SIZE)
    parser.add_argument('--reply-cap',type=int,default=REPLY_CAP)
    args = parser.parse_args()
    DEST, CHUNK_SIZE, REPLY_CAP = args.dest, args.chunk_size, args.reply_cap
    DEST.mkdir(exist_ok=True)
    asyncio.run(main())
