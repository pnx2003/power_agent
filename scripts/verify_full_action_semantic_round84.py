"""Real 80k-cap joint-thought/action MH requests, scoring, and physical billing."""
import argparse
import asyncio
import json
import os
from pathlib import Path
import sys

ROOT = Path('/cpfs01/pnx/power_agent')
sys.path[:0] = [str(ROOT), '/cpfs01/pnx/terminal-bench-2-1']
os.environ['LITELLM_LOCAL_MODEL_COST_MAP'] = 'True'
from power_agent.full_action_semantic_sampling_round84 import FullActionSemanticLLM
from power_agent.semantic_repair_sampling_round77 import VerifiedRecoveryMemory
from power_agent.diagnostic_experience_power import ReturnedTokenBudget
from power_agent.direct_action_reference_agent import OPEN_HEADER
from scripts.shared_endpoint_actor_reservations import acquire, release
from harbor.agents.terminus_2.terminus_json_plain_parser import TerminusJSONPlainParser


async def main(args):
    from dotenv import load_dotenv
    load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env')
    for key in ('http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY', 'all_proxy'):
        os.environ.pop(key, None)
    output = Path(args.output)
    output.write_text(json.dumps(dict(phase='waiting_admission', pid=os.getpid(), endpoint=args.api, model_calls=0))+'\n')
    claim = None
    while claim is None:
        claim = acquire(args.api, 1, output.stem, 'native-full80k-probe')
        if claim is None:
            await asyncio.sleep(5)
    model = FullActionSemanticLLM(model_name=args.model, api_base=args.api,
        tokenizer_path=args.tokenizer_path, alpha=1., proposal_temperature=1.,
        mcmc_steps=0, block_count=1, max_tokens=80000, max_input_tokens=262144,
        request_timeout_sec=args.request_timeout, direct_action_mode=False, action_prefill_mode=False,
        local_prefix_tokens=0, local_selection_seed=2026108400, full_action_mh=True)
    model.configure_experience('', 1., 1.)
    model.returned_budget = ReturnedTokenBudget(1_000_000_000)
    feedback = "FileNotFoundError: [Errno 2] No such file or directory: '/tmp/full_action_probe/reports'"
    instruction = 'Correct the missing reports directory and write a Python program producing 50 sine and cosine CSV rows. Return complete action JSON; do not execute commands in this protocol probe.'
    memory = VerifiedRecoveryMemory(ROOT/'artifacts/verified_public_recovery_memory_round77_20261013.json')
    model.repair_cases = memory.retrieve(instruction, feedback)
    model.repair_feedback = feedback
    calls, metas = [], []

    async def request(req):
        calls.append(json.loads(req.content))

    async def response(resp):
        await resp.aread()
        metas.append(resp.json()['meta_info'])

    model._client.event_hooks['request'] = [request]
    model._client.event_hooks['response'] = [response]
    try:
        template = Path('/cpfs01/pnx/miniconda3/envs/tb2.1/lib/python3.12/site-packages/harbor/agents/terminus_2/templates/terminus-json-plain.txt').read_text()
        system = template.format(instruction=instruction, terminal_state=feedback)
        response = await model.continue_action_response(prompt='Implement the repair and program; task_complete=false.',
            message_history=[dict(role='system', content=system)], prefix_token_ids=[],
            prefix_proposal_logprobs=[], prefix_base_logprobs=[], prefix_target_logprobs=[],
            max_new_tokens=80000, sampling_temperature=1., seed=2026108401)
        event = model.local_records[0]
        selected = event['proposal_ids'] if event['accepted'] else event['primary_ids']
        header = model.base_tokenizer.encode(OPEN_HEADER, add_special_tokens=False).ids
        parsed = TerminusJSONPlainParser().parse_response(response.content)
        checks = dict(both_native_requests_allow80000=[c['sampling_params']['max_new_tokens'] for c in calls[:2]]==[80000,80000],
            same_q0_context=calls[0]['input_ids']==calls[1]['input_ids'],
            natural_open_thought_header=calls[0]['input_ids'][-len(header):]==header,
            no_separate_short_thought_request=len([c for c in calls if c['sampling_params']['max_new_tokens']>0])==2,
            complete_both_actions=all(x['complete_action'] for x in model.full_action_score_records),
            both_full_command_sets_scored=all(x['parsed_commands_scored_in_full'] for x in model.full_action_score_records),
            score_links_to_actual_native_candidates=[x['native_response_ids'] for x in model.full_action_score_records]==[event['primary_ids'],event['proposal_ids']],
            q0_density_cancellation=abs(event['log_accept']-min(0.,2*(event['proposal_B']-event['primary_B'])))<1e-12,
            correct_retained_native_ids=response.completion_token_ids==selected,
            retained_score_alignment=len(response.completion_token_ids)==len(response.logprobs)==len(response.extra['target_logprobs']),
            all_physical_output_charged=sum(m['completion_tokens'] for m in metas)==model.returned_budget.used==response.usage.completion_tokens,
            all_inputs_billed=sum(m['prompt_tokens'] for m in metas)==response.usage.prompt_tokens,
            two_zero_output_scores=sum(c['sampling_params']['max_new_tokens']==0 for c in calls)==2,
            valid_selected_action=not parsed.error and bool(parsed.commands), candidate_tools_executed=event['candidate_tools_executed']==0)
        proof = dict(phase='terminal', pid=os.getpid(), endpoint=args.api, passed=all(checks.values()),
            checks=checks, model_calls=len(calls), physical_output=model.returned_budget.used,
            retained_native_tokens=len(selected), MH=event, actual_action=response.content,
            scope='Actual 80k-cap native thought/action, semantic scoring and accounting; no performance claim.', Fable_calls=0)
        output.write_text(json.dumps(proof, indent=2)+'\n')
        print(json.dumps({k:v for k,v in proof.items() if k not in ('MH','actual_action')}))
    except Exception as error:
        output.write_text(json.dumps(dict(phase='terminal', passed=False, pid=os.getpid(), endpoint=args.api,
            error=type(error).__name__+': '+str(error), model_calls=len(calls)), indent=2)+'\n')
        raise
    finally:
        await model._client.aclose()
        release(claim['token'], 'full80k_native_probe_terminal')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--api', default='http://127.0.0.1:18600/v1')
    parser.add_argument('--output', required=True)
    parser.add_argument('--model', default='Qwen/Qwen3.6-35B-A3B')
    parser.add_argument('--tokenizer-path', default='/cpfs01/pnx/models/Qwen/Qwen3.6-35B-A3B')
    parser.add_argument('--request-timeout', type=float, default=180.)
    asyncio.run(main(parser.parse_args()))
