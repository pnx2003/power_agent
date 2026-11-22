"""Actual native protocol and billing check for each distinct method, without tools."""
import asyncio
import json
import os
from pathlib import Path
import sys

SOURCE = Path(__file__).resolve().parents[1]
ROOT = Path('/cpfs01/pnx/power_agent')
sys.path[:0] = [str(SOURCE), str(ROOT), '/cpfs01/pnx/terminal-bench-2-1']
os.environ['LITELLM_LOCAL_MODEL_COST_MAP'] = 'True'
from power_agent.distinct_methods_round106 import ARMS, DistinctMethodsLLM, guidance, task_cases
from power_agent.semantic_repair_sampling_round77 import VerifiedRecoveryMemory
from power_agent.diagnostic_experience_power import ReturnedTokenBudget
from power_agent.direct_action_reference_agent import OPEN_HEADER
from scripts.shared_endpoint_actor_reservations import acquire, release
from scripts.tb21_grounded_repair_round73 import write
from harbor.agents.terminus_2.terminus_json_plain_parser import TerminusJSONPlainParser


async def main():
    from dotenv import load_dotenv
    load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env')
    for key in ('http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY', 'all_proxy'):
        os.environ.pop(key, None)
    output = ROOT / 'artifacts/tb21_native_qwen35_distinct_methods_round106_20261015.json'
    state = dict(phase='waiting_admission', pid=os.getpid(), passed=False, methods=[], model_calls=0)
    write(output, state)
    claim = None
    while claim is None:
        claim = acquire('http://127.0.0.1:18610/v1', 1, output.stem, 'distinct-method-native-probe')
        if claim is None:
            await asyncio.sleep(5)
    instruction = 'Create /tmp/method_probe/reports and write a Python program that produces a 50-row sine/cosine CSV in that directory. Return complete terminal action JSON with task_complete=false. Do not actually execute any commands in this protocol probe.'
    feedback = "FileNotFoundError: [Errno 2] No such file or directory: '/tmp/method_probe/reports'"
    memory = VerifiedRecoveryMemory(SOURCE / 'repair_memory.json')
    template = Path('/cpfs01/pnx/miniconda3/envs/tb2.1/lib/python3.12/site-packages/harbor/agents/terminus_2/templates/terminus-json-plain.txt').read_text()
    try:
        for mode in ARMS:
            model = DistinctMethodsLLM(model_name='Qwen/Qwen3.5-35B-A3B', api_base='http://127.0.0.1:18610/v1',
                tokenizer_path='/cpfs01/models/Qwen/Qwen3.5-35B-A3B', alpha=1., proposal_temperature=1.,
                mcmc_steps=0, block_count=1, max_tokens=80000, max_input_tokens=262144,
                request_timeout_sec=600, direct_action_mode=False, action_prefill_mode=False,
                local_prefix_tokens=0, full_action_mh=False, distinct_method=mode)
            model.configure_experience('', 1., 1.)
            model.returned_budget = ReturnedTokenBudget(1_000_000_000)
            model.task_instruction, model.repair_feedback = instruction, feedback
            calls, metas = [], []

            async def request(req):
                calls.append(json.loads(req.content))

            async def response(resp):
                await resp.aread()
                metas.append(resp.json()['meta_info'])

            model._client.event_hooks.update(request=[request], response=[response])
            try:
                cases = task_cases(memory, instruction, feedback) if mode == 'experience_prompt' else []
                extra = guidance(mode, memory, cases)
                response = await model.continue_action_response(prompt='Implement the program.' + extra,
                    message_history=[dict(role='system', content=template.format(instruction=instruction, terminal_state=feedback))],
                    prefix_token_ids=[], prefix_proposal_logprobs=[], prefix_base_logprobs=[], prefix_target_logprobs=[],
                    max_new_tokens=80000, sampling_temperature=1., seed=2026106101)
                parsed = TerminusJSONPlainParser().parse_response(response.content)
                positive = [c for c in calls if c['sampling_params']['max_new_tokens'] > 0]
                scores = [c for c in calls if c['sampling_params']['max_new_tokens'] == 0]
                header = model.base_tokenizer.encode(OPEN_HEADER, add_special_tokens=False).ids
                checks = dict(all_native_replies_allow80000=all(c['sampling_params']['max_new_tokens'] == 80000 for c in positive),
                    expected_generation_count=len(positive) == (2 if mode == 'task_best2' else 1),
                    natural_thought_header=all(c['input_ids'][-len(header):] == header for c in positive),
                    valid_selected_action=not parsed.error and bool(parsed.commands),
                    all_output_charged=sum(m['completion_tokens'] for m in metas) == response.usage.completion_tokens == model.returned_budget.used,
                    all_inputs_billed=sum(m['prompt_tokens'] for m in metas) == response.usage.prompt_tokens,
                    output_score_alignment=len(response.completion_token_ids) == len(response.logprobs) == len(response.extra['target_logprobs']),
                    no_old_MH=model.local_records == [], expected_score_count=len(scores) == (2 if mode == 'task_best2' else 0))
                if mode == 'task_best2':
                    record = model.selection_records[0]
                    chosen = record['proposal_ids'] if record['choose_proposal'] else record['primary_ids']
                    checks.update(same_context=positive[0]['input_ids'] == positive[1]['input_ids'],
                                  correct_argmax=record['choose_proposal'] == (record['proposal_B'] > record['primary_B']),
                                  selected_native_ids=response.completion_token_ids == chosen,
                                  no_candidate_tools=record['candidate_tools_executed'] == 0)
                else:
                    checks['guidance_in_actual_input'] = extra.strip() in model.base_tokenizer.decode(positive[0]['input_ids'])
                result = dict(method=mode, checks=checks, passed=all(checks.values()), calls=len(calls),
                              input_tokens=response.usage.prompt_tokens, output_tokens=response.usage.completion_tokens)
                state['methods'].append(result)
                state['model_calls'] += len(calls)
                write(output, state)
                print(json.dumps(result), flush=True)
            finally:
                await model._client.aclose()
        state.update(phase='terminal', passed=all(m['passed'] for m in state['methods']),
                     tool_calls=0, scope='Native generation, method selection and physical billing; performance not inferred.')
        write(output, state)
    except BaseException as error:
        state.update(phase='terminal', passed=False, error=type(error).__name__ + ': ' + str(error))
        write(output, state)
        raise
    finally:
        release(claim['token'], 'distinct_methods_probe_terminal')


if __name__ == '__main__':
    asyncio.run(main())
