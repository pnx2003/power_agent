"""Exercise real feedback transitions and serialized requests without a service."""
import asyncio
import copy
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import httpx
from dotenv import load_dotenv

os.environ['LITELLM_LOCAL_MODEL_COST_MAP'] = 'True'
ROOT = Path('/cpfs01/pnx/power_agent')
sys.path[:0] = [str(ROOT), '/cpfs01/pnx/terminal-bench-2-1']
from harbor.llms.chat import Chat
from power_agent.native_public_progress_round222 import NativePublicProgressAgent as ScreenFeedbackRecipeAgent
from scripts.audit_native_public_progress_round225 import audit_trial

DEST = ROOT/'artifacts/native_public_progress_audit_round225_20261017'


async def main():
    DEST.mkdir(exist_ok=True)
    load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env')
    manifest = json.loads((ROOT/'artifacts/tb21_manifest_qwen35_two_endpoint_sampling_round162_20261016.json').read_text())
    row = next(r for r in manifest['rows'] if r['arm'] == 'native_stats')
    config = json.loads(Path(row['configuration']).read_text())
    kwargs = dict(config['agent']['kwargs'], experiment_arm='native_public_progress')
    wire, transitions, density_records = [], [], []
    def action(command):
        return json.dumps(dict(analysis='Controlled public action', plan='inspect',
            commands=[dict(keystrokes=command,duration=.1)],task_complete=False))
    contents = iter([action('python probe.py\n'), action('python probe.py\n'),
        action('echo changed\n'), action('python probe.py\n'), action(''), action(''),
        'not JSON', action('echo clean\n'),
        json.dumps(dict(analysis='Continue',plan='inspect',commands=[],task_complete=False))])
    with patch('httpx.AsyncHTTPTransport.handle_async_request', side_effect=AssertionError('Real HTTP blocked')), \
         patch('httpx.HTTPTransport.handle_request', side_effect=AssertionError('Real HTTP blocked')):
        agent = ScreenFeedbackRecipeAgent(model_name=config['agent']['model_name'], logs_dir=DEST, **kwargs)
        agent._sample_serial = 0
        agent._stage = 1
        model = agent._llm
        model.recipe_emit = density_records.append
        events_path = DEST/'cumulative_mcmc_events.jsonl'
        old_event_count = len(events_path.read_text().splitlines()) if events_path.exists() else 0
        async def mock(request):
            body = json.loads(request.content)
            text = next(contents)
            ids = model.tokenizer.encode('Ready.', add_special_tokens=False).ids+[248069]
            ids += model.tokenizer.encode(text, add_special_tokens=False).ids+[248046]
            # Three whole probability groups retain .96 mass independently of
            # the agent's reconstruction. The sampled ID has mass .6.
            raw, tops = [], []
            for token in ids:
                others = [i for i in (140001, 140002, 140003) if i != token]
                native = body['sampling_params']['top_k']==-1
                raw.append([math.log(.001 if native else .6), token, None])
                tops.append([[math.log(.95/64),140000+j,None]for j in range(64)] if native else
                    [[math.log(.6), token, None], [math.log(.36), others[0], None], [math.log(.04), others[1], None]])
            data = dict(meta_info=dict(prompt_tokens=len(body['input_ids']), completion_tokens=len(ids),
                cached_tokens=0, finish_reason=dict(type='stop'), output_token_logprobs=raw,
                output_top_logprobs=tops))
            wire.append(dict(payload=body, response=data, at=datetime.now(timezone.utc).isoformat()))
            return httpx.Response(200, json=data)

        await model._client.aclose()
        async with httpx.AsyncClient(trust_env=False, transport=httpx.MockTransport(mock)) as client:
            model._client = client
            root, turns = Chat(model), []
            session = SimpleNamespace(environment=SimpleNamespace(session_id='mock-public-tool'))
            agent._incumbent_session = session
            outputs = ['unchanged result\n','unchanged result\n','changed result\n',
                'different result\n','waiting\n','waiting\n','','clean result\n','']
            for index, expected in enumerate([False, False, True, False, False, False, False, True, False]):
                chat, prompt, pending = agent._context_for_state(root, 'Inspect the public task.', turns)
                agent._active_sampling_temperature = agent._incumbent_temperature
                turn = await agent._propose_next_turn(chat, prompt, 2026106101)
                params = wire[-1]['payload']['sampling_params']
                assert params['temperature'] == 1.
                assert params['presence_penalty'] == (1.5 if expected else 0.)
                assert params['top_p'] == (.95 if expected else 1.)
                assert params['top_k'] == (20 if expected else -1)
                assert params['max_new_tokens'] == 80000 and params['sampling_seed'] is None
                assert turn.response.completion_token_ids == [r[1] for r in wire[-1]['response']['meta_info']['output_token_logprobs']]
                assert all(math.isclose(x, math.log(.6/.96) if expected else math.log(.001), abs_tol=1e-10)
                           for x in turn.base_logprobs+turn.proposal_logprobs)
                if index < 9:
                    # The real transition/parser/context hooks run. Only the
                    # tool's already returned text is supplied by this probe.
                    result = await agent._advance_turn_in_branch(turn, session, pending,
                        execution_result=(False, outputs[index]))
                    transitions.append(dict(sample_id=turn.sample_id, observation=result[0],
                        recovery=agent.public_progress_modes[-1]['recovery']))
                turns.append(turn)
            assert 'ERROR:' in transitions[6]['observation']
            assert [r['recovery'] for r in transitions] == [False,True,False,False,False,False,True,False,False]
            assert [r['repeated_action'] for r in agent.public_progress_modes] == [False,True,False,False,False,False,False,False,False]
            assert agent.repeated_action_limit == 8 and not agent._loop_stop
            tokens = sum(len(w['response']['meta_info']['output_token_logprobs']) for w in wire)
            assert model.returned_budget.used == tokens
    fixture = DEST/'audit_input'
    (fixture/'agent').mkdir(parents=True, exist_ok=True)
    requests = [dict(serial=i+1, at=w['at'], payload=w['payload']) for i, w in enumerate(wire)]
    responses = [dict(serial=i+1, sampling_params=w['payload']['sampling_params'], usage=w['response']['meta_info']) for i, w in enumerate(wire)]
    def save_lines(path, rows):
        path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    save_lines(fixture/'native_public_progress_requests_round225.jsonl', requests)
    save_lines(fixture/'physical-rpc.jsonl', responses)
    events = [json.loads(v) for v in events_path.read_text().splitlines()[old_event_count:]]
    save_lines(fixture/'agent/cumulative_mcmc_events.jsonl', events)
    save_lines(fixture/'agent/code_recipe_steps_round157.jsonl', density_records)
    (fixture/'outcome.json').write_text(json.dumps(dict(physical_RPC=dict(requests=len(requests), responses=len(responses)), output_charge=model.returned_budget.used, cpu_fixture_only=True)))
    positive = audit_trial(fixture, 'native_public_progress')
    assert positive['all_checked_consistent'], positive
    negative = []
    for index, wrong in [(2, dict(presence_penalty=0.)), (3, dict(presence_penalty=1.5))]:
        altered_requests, altered_responses = copy.deepcopy(requests), copy.deepcopy(responses)
        altered_requests[index]['payload']['sampling_params'].update(wrong)
        altered_responses[index]['sampling_params'].update(wrong)
        save_lines(fixture/'native_public_progress_requests_round225.jsonl', altered_requests)
        save_lines(fixture/'physical-rpc.jsonl', altered_responses)
        check = audit_trial(fixture, 'native_public_progress')
        assert any(e['kind']=='request_public_policy' for e in check['errors']), check
        negative.append(dict(corrupted_request=index+1, audit=check))
    save_lines(fixture/'native_public_progress_requests_round225.jsonl', requests)
    save_lines(fixture/'physical-rpc.jsonl', responses)
    bad_events = copy.deepcopy(events)
    first_sample = next(e for e in bad_events if e.get('event')=='sample')
    for key in ['base_logprobs','proposal_logprobs']:
        first_sample[key] = [x-math.log(.95) for x in first_sample[key]]
    save_lines(fixture/'agent/cumulative_mcmc_events.jsonl', bad_events)
    wrong_native_density = audit_trial(fixture, 'native_public_progress')
    assert any(e['kind']=='published_density' for e in wrong_native_density['errors'])
    negative.append(dict(corruption='renormalize_raw_native_by_top64_mass', audit=wrong_native_density))
    save_lines(fixture/'agent/cumulative_mcmc_events.jsonl', events)
    bad_modes = copy.deepcopy(events)
    repeated_mode = next(e for e in bad_modes if e.get('event')=='native_public_progress_mode' and e['repeated_action'])
    repeated_mode['identical_action_output_occurrences'] = 1
    save_lines(fixture/'agent/cumulative_mcmc_events.jsonl', bad_modes)
    wrong_repeat = audit_trial(fixture, 'native_public_progress')
    assert any(e['kind']=='public_repetition_replay' for e in wrong_repeat['errors'])
    negative.append(dict(corruption='wrong_public_repeat_count', audit=wrong_repeat))
    save_lines(fixture/'agent/cumulative_mcmc_events.jsonl', events)
    (DEST/'independent_audit.json').write_text(json.dumps(dict(positive=positive, negative_controls=negative), indent=2)+'\n')
    result = dict(at=datetime.now(timezone.utc).isoformat(), complete=True,
        actual_model_calls=0, actual_network_calls=0, environment_calls=0,
        mock_requests=len(wire), mock_output_tokens=tokens, charged_tokens=model.returned_budget.used,
        actual_request_modes=[w['payload']['sampling_params'] for w in wire],
        transitions=transitions, all_context_wire_density_charge_checks_consistent=True, independent_request_audit_consistent=True, negative_policy_controls_rejected=2, wrong_native_top64_normalization_rejected=True, wrong_public_repeat_count_rejected=True, empty_polls_and_changed_output_remain_native=True,
        task_gain_proven=False,
        scope='Actual constructor, proposal/parser, transition and context hooks; MockTransport supplies every model reply, tool result text is supplied. No real service or task-gain evidence.')
    (DEST/'result.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ['actual_request_modes','transitions']}))


if __name__ == '__main__':
    asyncio.run(main())
