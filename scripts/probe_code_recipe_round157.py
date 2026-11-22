"""Finish the registered six scalar transport calls using actual recipe code."""
import asyncio
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import httpx

ROOT = Path('/cpfs01/pnx/power_agent')
sys.path[:0] = [str(ROOT), '/cpfs01/pnx/terminal-bench-2-1']
from power_agent.code_recipe_sampling_round157 import CodeRecipeLLM
from research.sampling.power_sampling import _Usage
from scripts.shared_endpoint_actor_reservations import acquire, release

DEST = ROOT / 'artifacts/code_recipe_transport_round157_20261016'
API = 'http://127.0.0.1:18610/v1'
MODE = 'paired'


def save(name, value):
    path = DEST / name
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


async def main():
    if (DEST / 'result.json').exists():
        raise RuntimeError('Registered transport already has a result; inspect it before any new calls')
    contexts = json.loads((ROOT / 'artifacts/structured_action_transport_round152_20261016/protocol.json').read_text())['contexts']
    arms = ['native_stats', 'code_recipe'] if MODE == 'paired' else ['general_recipe']
    save('qualification_registration.json', dict(at=datetime.now(timezone.utc).isoformat(),
         contexts=[dict(source=c['outcome'], input_tokens=len(c['input_ids'])) for c in contexts],
         arms=arms, calls=len(arms)*len(contexts), output_cap=64,
         test='Same-forward sampled-token support and joint-filter normalization; no efficacy claim'))
    claim = None
    while claim is None:
        claim = acquire(API, 1, 'code-recipe-transport-round157', 'recipe-transport')
        if claim is None:
            await asyncio.sleep(3)
    costs = dict(requests=0, responses=0, input_tokens=0, output_tokens=0)
    records = []
    def wire(event):
        with (DEST / 'physical-rpc.jsonl').open('a') as stream:
            stream.write(json.dumps(event) + '\n')
    try:
        async with httpx.AsyncClient(trust_env=False, timeout=180.) as client:
            for index, context in enumerate(contexts):
                for arm in arms:
                    model = object.__new__(CodeRecipeLLM)
                    model.enable_code_recipe = arm != 'native_stats'
                    if arm == 'general_recipe':
                        model.recipe_parameters = dict(temperature=1., presence_penalty=1.5)
                    charged = []
                    model.returned_budget = SimpleNamespace(allowance=lambda n: n, charge=charged.append)
                    model.stop_token_ids = [248044, 248046]
                    model.recipe_records = []
                    model.recipe_emit = lambda r: None
                    async def generate(payload):
                        costs['requests'] += 1
                        wire(dict(event='request', case=index, arm=arm, payload=payload))
                        save('state.json', dict(phase='running', costs=costs))
                        response = await client.post(API.removesuffix('/v1') + '/generate', json=payload)
                        response.raise_for_status()
                        row = response.json()
                        costs['responses'] += 1
                        costs['input_tokens'] += row['meta_info']['prompt_tokens']
                        costs['output_tokens'] += row['meta_info']['completion_tokens']
                        wire(dict(event='response', case=index, arm=arm, row=row))
                        return row
                    model._post_generate = generate
                    usage = _Usage()
                    ids, q, reference, stopped = await model._generate_suffix_at_temperature(
                        context['input_ids'], 64, usage, .6 if arm == 'code_recipe' else 1.)
                    assert charged == [len(ids)] and len(q) == len(ids) and q == reference
                    assert all(p <= 1e-5 for p in q)
                    records.append(dict(case=index, arm=arm, output_tokens=len(ids),
                                        charged=charged[0], stopped=stopped, record=model.recipe_records[0]))
        save('result.json', dict(at=datetime.now(timezone.utc).isoformat(), complete=True,
             cases=records, costs=costs, same_forward_support_and_density_checks=True,
             source_model_card='https://huggingface.co/Qwen/Qwen3.5-35B-A3B', task_gain_proven=False))
        save('state.json', dict(phase='terminal', costs=costs))
        print(json.dumps(dict(complete=True, costs=costs)))
    except BaseException as error:
        save('state.json', dict(phase='error', costs=costs, error=repr(error)))
        raise
    finally:
        release(claim['token'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--api', default=API)
    parser.add_argument('--dest', type=Path, default=DEST)
    parser.add_argument('--mode', choices=['paired', 'general'], default=MODE)
    args = parser.parse_args()
    API, DEST, MODE = args.api, args.dest, args.mode
    DEST.mkdir(exist_ok=True)
    asyncio.run(main())
