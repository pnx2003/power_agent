"""Exercise public repetition/error recovery through actual hooks with mock replies."""
import asyncio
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

DEST = ROOT/'artifacts/native_public_progress_cpu_round222_20261017'


async def main():
    DEST.mkdir(exist_ok=True)
    load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env')
    manifest = json.loads((ROOT/'artifacts/tb21_manifest_qwen35_two_endpoint_sampling_round162_20261016.json').read_text())
    row = next(r for r in manifest['rows'] if r['arm'] == 'native_stats')
    config = json.loads(Path(row['configuration']).read_text())
    kwargs = dict(config['agent']['kwargs'], experiment_arm='native_public_progress')
    wire, transitions = [], []
    contents = iter([
        '{"analysis":"Inspect","plan":"check","commands":[{"keystrokes":"python probe.py\\n","duration":0.1}]}',
        '{"analysis":"Repeat","plan":"check","commands":[{"keystrokes":"python probe.py\\n","duration":0.1}]}',
        '{"analysis":"Escape","plan":"inspect","commands":[{"keystrokes":"echo changed\\n","duration":0.1}]}',
        'not JSON',
        '{"analysis":"Repair","plan":"check","commands":[{"keystrokes":"echo clean\\n","duration":0.1}]}',
        '{"analysis":"Continue","plan":"inspect","commands":[]}',
    ])
    with patch('httpx.AsyncHTTPTransport.handle_async_request', side_effect=AssertionError('Real HTTP blocked')), \
         patch('httpx.HTTPTransport.handle_request', side_effect=AssertionError('Real HTTP blocked')):
        agent = ScreenFeedbackRecipeAgent(model_name=config['agent']['model_name'], logs_dir=DEST, **kwargs)
        agent._sample_serial = 0
        agent._stage = 1
        model = agent._llm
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
            wire.append(dict(payload=body, response=data))
            return httpx.Response(200, json=data)

        await model._client.aclose()
        async with httpx.AsyncClient(trust_env=False, transport=httpx.MockTransport(mock)) as client:
            model._client = client
            root, turns = Chat(model), []
            session = SimpleNamespace(environment=SimpleNamespace(session_id='mock-public-tool'))
            agent._incumbent_session = session
            outputs = ['unchanged result\n', 'unchanged result\n', 'changed result\n', '', 'clean result\n']
            for index, expected in enumerate([False, False, True, False, True, False]):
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
                if index < 5:
                    # The real transition/parser/context hooks run. Only the
                    # tool's already returned text is supplied by this probe.
                    result = await agent._advance_turn_in_branch(turn, session, pending,
                        execution_result=(False, outputs[index]))
                    transitions.append(dict(sample_id=turn.sample_id, observation=result[0],
                        recovery=agent.public_progress_modes[-1]['recovery']))
                turns.append(turn)
            assert 'ERROR:' in transitions[3]['observation']
            assert [r['recovery'] for r in transitions] == [False, True, False, True, False]
            assert [r['repeated_action'] for r in agent.public_progress_modes] == [False, True, False, False, False]
            assert agent.repeated_action_limit == 8 and not agent._loop_stop
            tokens = sum(len(w['response']['meta_info']['output_token_logprobs']) for w in wire)
            assert model.returned_budget.used == tokens
    result = dict(at=datetime.now(timezone.utc).isoformat(), complete=True,
        actual_model_calls=0, actual_network_calls=0, environment_calls=0,
        mock_requests=len(wire), mock_output_tokens=tokens, charged_tokens=model.returned_budget.used,
        actual_request_modes=[w['payload']['sampling_params'] for w in wire],
        transitions=transitions, all_context_wire_density_charge_checks_consistent=True,
        task_gain_proven=False,
        scope='Actual constructor, proposal/parser, transition and context hooks; MockTransport supplies every model reply, tool result text is supplied. No real service or task-gain evidence.')
    (DEST/'result.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ['actual_request_modes','transitions']}))


if __name__ == '__main__':
    asyncio.run(main())
