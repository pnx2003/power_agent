"""Fixed paired diagnostic, admitted only after the prior endpoint fully drains."""
import argparse
import asyncio
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys

import httpx
from dotenv import load_dotenv

ROOT = Path('/cpfs01/pnx/power_agent')
SOURCE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SOURCE), str(ROOT), '/cpfs01/pnx/terminal-bench-2-1']
from power_agent.singleton_length_thought_round264 import SingletonLengthThoughtAgent
from power_agent.singleton_length_audit_round264 import audit_singleton_length_reply
from research.sampling.power_sampling import _Usage
from scripts.shared_endpoint_actor_reservations import acquire, release, snapshot, canonical_endpoint, process_live
from scripts.sampling_confirmation_round171 import endpoints_ready
from scripts.sampling_feedback_confirmation_round235 import select_development_candidate
from harbor.agents.terminus_2.terminus_json_plain_parser import TerminusJSONPlainParser

ART = ROOT/'artifacts'
DEST = ART/'singleton_length_diagnostic_round265_20261017'
PREVIOUS = 'qwen35_length_thought_screen_round255_20261017'
PROMPT = ('Return exactly this JSON and no other answer text: '
          '{"analysis":"ready","plan":"finish","commands":[],"task_complete":true}. '
          'No commands or external information are needed.')


def save(dest, name, data):
    p = dest/name
    tmp = p.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2)+'\n')
    tmp.replace(p)


def endpoint_drained(api, art=ART):
    queue = json.loads((art/f'tb21_queue_{PREVIOUS}.json').read_text())
    analysis = json.loads((art/f'tb21_analysis_{PREVIOUS}.json').read_text())
    audit = json.loads((art/f'sampling_mechanism_audit_{PREVIOUS}.json').read_text())
    rows = [r for r in queue['rows'] if r['endpoint'] == api]
    outcomes = {(r['task'], r['arm']):r for r in analysis['records']}
    checked = {(r['task'], r['arm']):r['all_checked_consistent'] for r in audit['static_records']}
    return len(rows) == 32 and all(r['phase'] == 'driver_terminal' and not process_live(r.get('pid'))
        and outcomes.get((r['task'], r['arm']), {}).get('phase') == 'terminal'
        and outcomes[r['task'], r['arm']]['resources'] and outcomes[r['task'], r['arm']]['cleanup']
        and checked.get((r['task'], r['arm'])) is True for r in rows)


def action_status(ids, tokenizer):
    closed = 248069 in ids
    valid = False
    if closed:
        body = [i for i in ids[ids.index(248069)+1:] if i not in [248044, 248046]]
        valid = not bool(TerminusJSONPlainParser().parse_response(
            tokenizer.decode(body, skip_special_tokens=False)).error)
    return dict(natural_thought_close=closed, natural_role_stop=any(i in [248044, 248046] for i in ids),
                valid_action_parsed=valid)


async def main(api, run_dest):
    protocol = json.loads((DEST/'protocol.json').read_text())
    run_dest.mkdir(parents=True, exist_ok=True)
    assert not (run_dest/'registration.json').exists(), 'Inspect the original attempt; do not rerun calls'
    for f in protocol['frozen_files']:
        assert Path(f['path']).read_bytes() == Path(f['snapshot']).read_bytes()
    fixtures = json.loads((DEST/'fixtures.json').read_text())['records']
    assert len(fixtures) == 12 and len({r['key'] for r in fixtures}) == 12
    costs = dict(requests=0, responses=0, usage_responses=0, known_input_tokens=0, known_output_tokens=0)
    records, claim = [], None
    save(run_dest, 'registration.json', dict(at=datetime.now(timezone.utc).isoformat(), pid=os.getpid(),
        endpoint=api, source=str(SOURCE), protocol=str(DEST/'protocol.json'),
        fresh_short_paths=2, saved_prefix_paths=24, all_paths_retained=True,
        no_task_or_verifier_calls=True, task_gain_proven=False))
    try:
        while claim is None:
            decision = select_development_candidate()
            gate = dict(prior_endpoint_drained=endpoint_drained(api),
                        confirmation_priority=decision['selected'] is not None or decision['status'] == 'unresolved_scores',
                        confirmation_status=decision['status'])
            used = sum(r['slots'] for r in snapshot()['reservations'] if r['endpoint'] == canonical_endpoint(api))
            save(run_dest, 'state.json', dict(at=datetime.now(timezone.utc).isoformat(),
                phase='waiting_endpoint', pid=os.getpid(), endpoint=api, gate=gate, occupied_slots=used, costs=costs))
            if gate['prior_endpoint_drained'] and not gate['confirmation_priority'] and used == 0:
                if endpoints_ready(dict(rows=[dict(endpoint=api)])).get(api):
                    claim = acquire(api, 1, 'singleton-length265-'+canonical_endpoint(api), 'singleton-length-diagnostic')
                    if claim and sum(r['slots'] for r in snapshot()['reservations']
                            if r['endpoint'] == canonical_endpoint(api)) > 4:
                        release(claim['token']);claim = None
            if claim is None:
                await asyncio.sleep(30)
        save(run_dest, 'launch.json', dict(at=datetime.now(timezone.utc).isoformat(), pid=os.getpid(),
            endpoint=api, source=str(SOURCE), admission_gate=gate))
        load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env')
        manifest = json.loads((ART/f'tb21_manifest_{PREVIOUS}.json').read_text())
        row = next(r for r in manifest['rows'] if r['endpoint'] == api)
        config = json.loads(Path(row['configuration']).read_text())
        cases = [dict(key='fresh_short', arm_order=protocol['arms'], fresh=True)] + fixtures
        for fixture in cases:
            for arm in fixture['arm_order']:
                kwargs = dict(config['agent']['kwargs']);kwargs.update(api_base=api, experiment_arm=arm)
                model = SingletonLengthThoughtAgent(model_name=config['agent']['model_name'], logs_dir=run_dest, **kwargs)._llm
                wire, requests = [], {}
                def append(event):
                    with (run_dest/'physical_rpc.jsonl').open('a') as stream:
                        stream.write(json.dumps(dict(prefix_key=fixture['key'], arm=arm, **event))+'\n')
                async def before(request):
                    costs['requests'] += 1;serial = costs['requests']
                    request.extensions['singleton_probe_serial'] = serial
                    requests[serial] = json.loads(request.content)
                    append(dict(event='request', serial=serial, payload=requests[serial]))
                    save(run_dest, 'state.json', dict(at=datetime.now(timezone.utc).isoformat(), phase='running',
                        pid=os.getpid(), prefix_key=fixture['key'], arm=arm, costs=costs, completed_paths=len(records)))
                async def after(response):
                    await response.aread();serial = response.request.extensions['singleton_probe_serial']
                    data = response.json();costs['responses'] += 1
                    append(dict(event='response', serial=serial, status=response.status_code, response=data))
                    if response.is_success:
                        meta = data['meta_info'];costs['usage_responses'] += 1
                        costs['known_input_tokens'] += meta['prompt_tokens']
                        costs['known_output_tokens'] += meta['completion_tokens']
                        wire.append(dict(payload=requests[serial], response=data))
                await model._client.aclose()
                async with httpx.AsyncClient(trust_env=False, timeout=300.,
                        event_hooks=dict(request=[before], response=[after])) as client:
                    model._client = client;charge_before = model.returned_budget.used
                    if fixture.get('fresh'):
                        response = await model.continue_action_response(prompt=PROMPT, message_history=[],
                            prefix_token_ids=[], prefix_base_logprobs=[], prefix_proposal_logprobs=[],
                            max_new_tokens=4096, sampling_temperature=.6, seed=2026106101)
                        dual = response.extra['dual_logprobs']
                        published = dict(completion_token_ids=response.completion_token_ids,
                            base_logprobs=dual['base_logprobs'], proposal_logprobs=dual['proposal_logprobs'])
                        status = response.extra['generation_status'];prior_meta = None;cap = 4096
                    else:
                        prior_meta = fixture['prior_code_meta']
                        prior = model.prime_code_prefix(fixture['input_prompt_ids'],
                            prior_meta['output_token_logprobs'], prior_meta['output_top_logprobs'])
                        assert prior == fixture['prior_reply_ids']
                        model.phase_existing_reply_ids = prior
                        ids, base, q, stopped = await model._generate_suffix_at_temperature(
                            fixture['input_prompt_ids']+prior, 2050, _Usage(), .6)
                        published = dict(completion_token_ids=ids, base_logprobs=base, proposal_logprobs=q)
                        status = 'natural_role_stop' if stopped else 'diagnostic_length_cap'
                        cap = len(prior)+2050
                audit = audit_singleton_length_reply(wire, published, reply_cap=cap, prior_meta=prior_meta,
                    early_enabled=arm == 'singleton_length_thought_native')
                charged = model.returned_budget.used-charge_before
                assert audit['consistent'] and charged == len(published['completion_token_ids'])
                records.append(dict(prefix_key=fixture['key'], arm=arm, status=status, audit=audit,
                    charged_tokens=charged, new_tokens=len(published['completion_token_ids']),
                    stages=model.phase_records, **action_status(published['completion_token_ids'], model.base_tokenizer)))
                save(run_dest, 'progress.json', dict(at=datetime.now(timezone.utc).isoformat(), records=records, costs=costs))
        assert len(records) == 26 and len({(r['prefix_key'], r['arm']) for r in records}) == 26
        fresh = [r for r in records if r['prefix_key'] == 'fresh_short']
        early = [r for r in records if r['arm'] == 'singleton_length_thought_native'
                 and r['audit']['trigger_reason'] == 'singleton_support'
                 and r['audit']['trigger_at_reply_tokens'] < 8192]
        release(claim['token']);released = claim['token'];claim = None
        assert not any(r['token'] == released for r in snapshot()['reservations'])
        result = dict(at=datetime.now(timezone.utc).isoformat(), complete=True, endpoint=api,
            qualified=all(r['status'] == 'complete' and r['valid_action_parsed'] for r in fresh) and bool(early)
                and costs['requests'] == costs['responses'] == costs['usage_responses'],
            actual_early_native_paths=len(early), records=records, costs=costs,
            unknown_usage_requests=costs['requests']-costs['usage_responses'], actor_released=True,
            model_reply_cap=80000, diagnostic_new_token_caps=dict(fresh=4096, checkpoint=2050),
            task_calls=0, environment_calls=0, task_gain_proven=False,
            scope='All12 historical prefixes, both new arms and both fresh paths retained. Exploratory '
                  'development diagnostic after261/262/254; no task accuracy or independent confirmation. '
                  'No output is selected to resume an old task. Valid JSON and suffix escape do not prove task success.')
        save(run_dest, 'result.json', result)
        save(run_dest, 'state.json', dict(at=result['at'], phase='terminal', costs=costs, qualified=result['qualified']))
        print(json.dumps({k:v for k,v in result.items() if k != 'records'}), flush=True)
    except BaseException as error:
        save(run_dest, 'state.json', dict(at=datetime.now(timezone.utc).isoformat(), phase='error',
            pid=os.getpid(), error=repr(error), costs=costs, records=records))
        raise
    finally:
        if claim:release(claim['token'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--endpoint', choices=['http://109.22.128.148:18600/v1', 'http://127.0.0.1:18610/v1'], required=True)
    parser.add_argument('--dest', type=Path, required=True)
    args = parser.parse_args()
    asyncio.run(main(args.endpoint, args.dest))
