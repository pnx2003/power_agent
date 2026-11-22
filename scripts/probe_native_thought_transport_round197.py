"""Native two-stage HTTP path; offline qualification or a registered real probe."""
import argparse
import asyncio
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys

import httpx
from dotenv import load_dotenv

ROOT = Path('/cpfs01/pnx/power_agent')
sys.path[:0] = [str(ROOT), '/cpfs01/pnx/terminal-bench-2-1']
from power_agent.native_thought_recipe_round197 import NativeThoughtRecipeAgent
from scripts.audit_native_thought_recipe_round197 import audit_native_thought_reply
from scripts.shared_endpoint_actor_reservations import acquire, release, process_live

APIS = ['http://109.22.128.148:18600/v1', 'http://127.0.0.1:18610/v1']
PROMPT = ('Return exactly this JSON object and no other answer text: '
          '{"analysis":"ready","plan":"finish","commands":[],"task_complete":true}. '
          'No commands or external information are needed.')
CAP = 4096


def save(dest, name, data):
    path = dest/name
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2)+'\n')
    temporary.replace(path)


def primary_settled(api=None):
    path = ROOT/'artifacts/tb21_queue_qwen35_phase_sampling_round192_20261016.json'
    queue = json.loads(path.read_text())
    rows=[row for row in queue['rows'] if api is None or row['endpoint']==api]
    return bool(rows) and all(row['phase']=='driver_terminal' and not process_live(row.get('pid')) for row in rows)


async def run(dest, *, offline=False, wait_primary=False):
    dest.mkdir(parents=True, exist_ok=True)
    if (dest/'registration.json').exists():
        raise RuntimeError('Already registered. Inspect existing attempt; do not replay model calls.')
    for filename in ['native_thought_recipe_round197.py', 'phase_recipe_round188.py', 'code_recipe_sampling_round157.py']:
        assert (ROOT/'power_agent'/filename).read_bytes() == (
            ROOT/'artifacts/native_thought_recipe_round197_20261017/source'/filename).read_bytes()
    assert (ROOT/'scripts/audit_phase_recipe_round188.py').read_bytes() == (
        ROOT/'artifacts/native_thought_recipe_round197_20261017/source/audit_phase_recipe_round188.py').read_bytes()
    save(dest, 'registration.json', dict(at=datetime.now(timezone.utc).isoformat(), offline=offline,
        endpoints=APIS, arms=['native_thought_precise_action', 'split_native_control'], prompt=PROMPT,
        max_new_tokens_per_reply=CAP, model_reply_limit=80000, max_stage_requests_without_retries=8,
        retries='Original transport permits up to3 HTTP attempts per stage; every attempt recorded.',
        max_returned_tokens=4*CAP, all_results_retained=True, formal_task_calls=0,
        environment_calls=0, task_gain_proven=False,
        scope='Transport qualification only. Require naturally sampled boundary on each endpoint/arm for two-stage qualification. No task-efficacy conclusion.'))
    if not offline and not wait_primary and not primary_settled():
        raise RuntimeError('Old workers still live. Use --wait-primary to wait for each endpoint release.')
    load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env')
    manifest = json.loads((ROOT/'artifacts/tb21_manifest_qwen35_two_endpoint_sampling_round162_20261016.json').read_text())
    row = next(row for row in manifest['rows'] if row['arm'] == 'code_recipe')
    config = json.loads(Path(row['configuration']).read_text())
    costs = dict(requests=0, responses=0, known_input_tokens=0, known_output_tokens=0)
    records = []
    endpoint_qualification = {}
    claim = None
    try:
        for endpoint_index, api in enumerate(APIS):
            if not offline:
                while not primary_settled(api):
                    save(dest,'state.json',dict(phase='waiting_endpoint',pid=os.getpid(),endpoint=api,
                        at=datetime.now(timezone.utc).isoformat(),actual_model_calls=costs['requests'],
                        costs=costs,records=records))
                    await asyncio.sleep(45)
                while claim is None:
                    claim = acquire(api, 1, 'native-thought-transport-round197', 'recipe-transport')
                    if claim is None:
                        await asyncio.sleep(3)
            arms = ['native_thought_precise_action', 'split_native_control']
            if '109.22.128.148' in api:
                arms.reverse()
            for arm in arms:
                kwargs = dict(config['agent']['kwargs'])
                kwargs.update(api_base=api, experiment_arm=arm)
                agent = NativeThoughtRecipeAgent(model_name=config['agent']['model_name'], logs_dir=dest, **kwargs)
                model = agent._llm
                wire, requests = [], {}

                def append(event):
                    with (dest/'physical_rpc.jsonl').open('a') as stream:
                        stream.write(json.dumps(dict(endpoint=api, arm=arm, offline=offline, **event))+'\n')

                async def before(request):
                    costs['requests'] += 1
                    serial = costs['requests']
                    request.extensions['phase_probe_serial'] = serial
                    payload = json.loads(request.content)
                    requests[serial] = payload
                    append(dict(event='request', serial=serial, payload=payload))
                    save(dest, 'state.json', dict(phase='running', offline=offline, costs=costs, records=records))

                async def after(response):
                    await response.aread()
                    serial = response.request.extensions['phase_probe_serial']
                    data = response.json()
                    costs['responses'] += 1
                    append(dict(event='response', serial=serial, status=response.status_code, response=data))
                    if response.is_success:
                        meta = data['meta_info']
                        costs['known_input_tokens'] += meta['prompt_tokens']
                        costs['known_output_tokens'] += meta['completion_tokens']
                        wire.append(dict(payload=requests[serial], response=data))

                pieces = None
                if offline:
                    thought = model.tokenizer.encode('Ready.', add_special_tokens=False).ids+[248069]
                    answer = model.tokenizer.encode('{"analysis":"ready","plan":"finish","commands":[],"task_complete":true}', add_special_tokens=False).ids+[248046]
                    pieces = iter([thought, answer])

                async def mock(request):
                    payload = json.loads(request.content)
                    ids = next(pieces)
                    return httpx.Response(200, json=dict(meta_info=dict(prompt_tokens=len(payload['input_ids']),
                        completion_tokens=len(ids), cached_tokens=0, finish_reason=dict(type='stop'),
                        output_token_logprobs=[[math.log(.6), i, None] for i in ids],
                        output_top_logprobs=[[[math.log(.6), i, None], [math.log(.36), (i+1001)%200000, None],
                                             [math.log(.04), (i+2003)%200000, None]] for i in ids])))

                await model._client.aclose()
                async with httpx.AsyncClient(trust_env=False, timeout=300.,
                        transport=httpx.MockTransport(mock) if offline else None,
                        event_hooks=dict(request=[before], response=[after])) as client:
                    model._client = client
                    charged_before = model.returned_budget.used
                    response = await model.continue_action_response(prompt=PROMPT, message_history=[],
                        prefix_token_ids=[], prefix_proposal_logprobs=[], prefix_base_logprobs=[],
                        max_new_tokens=CAP, sampling_temperature=.6, seed=2026106101)
                dual = response.extra['dual_logprobs']
                published = dict(completion_token_ids=response.completion_token_ids,
                    base_logprobs=dual['base_logprobs'], proposal_logprobs=dual['proposal_logprobs'])
                audit = audit_native_thought_reply(wire, published, reply_cap=CAP, action_code=arm=='native_thought_precise_action',
                    role_stops=model.stop_token_ids)
                assert audit['consistent'], audit
                assert model.returned_budget.used-charged_before == len(response.completion_token_ids)
                records.append(dict(endpoint=api, arm=arm, audit=audit, stages=model.phase_records,
                    charged_tokens=model.returned_budget.used-charged_before,
                    generation_status=response.extra['generation_status'], **published))
                save(dest, 'state.json', dict(phase='running', offline=offline, costs=costs, records=records))
            if claim:
                release(claim['token'])
                claim = None
            cases=[row for row in records if row['endpoint']==api]
            endpoint_qualification[api]=dict(at=datetime.now(timezone.utc).isoformat(),offline=offline,
                qualified=not offline and len(cases)==2 and all(len(r['stages'])==2 and
                    r['generation_status']=='complete' and r['audit']['consistent'] for r in cases),
                arms=[r['arm']for r in cases],case_summary=[dict(arm=r['arm'],audit=r['audit'],
                    generation_status=r['generation_status'],charged_tokens=r['charged_tokens'])for r in cases])
            save(dest,'endpoint_qualification.json',endpoint_qualification)
        result = dict(at=datetime.now(timezone.utc).isoformat(), complete=True, offline=offline,
            transport_qualified=not offline and all(len(r['stages'])==2 and r['generation_status']=='complete' for r in records),
            all_wire_audits_consistent=True, costs=costs, records=records,
            actual_model_calls=0 if offline else costs['requests'], formal_task_calls=0,
            environment_calls=0, task_gain_proven=False)
        save(dest, 'result.json', result)
        save(dest, 'state.json', dict(phase='terminal', offline=offline, costs=costs))
        print(json.dumps({k:v for k,v in result.items() if k!='records'}), flush=True)
    except BaseException as error:
        save(dest, 'state.json', dict(phase='error', offline=offline, error=repr(error), costs=costs, records=records))
        raise
    finally:
        if claim:
            release(claim['token'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--offline', action='store_true')
    parser.add_argument('--wait-primary', action='store_true')
    parser.add_argument('--dest', type=Path, required=True)
    args = parser.parse_args()
    asyncio.run(run(args.dest, offline=args.offline, wait_primary=args.wait_primary))
