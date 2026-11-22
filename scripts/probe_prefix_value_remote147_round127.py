"""Native end-to-end single-response proof before starting task trials."""
import asyncio
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path('/cpfs01/pnx/power_agent')
sys.path[:0] = [str(ROOT), '/cpfs01/pnx/terminal-bench-2-1']
from power_agent.prefix_value_decoding_round127 import PrefixValueLLM, tilted_probabilities
from power_agent.diagnostic_experience_power import ReturnedTokenBudget


async def main():
    os.environ.setdefault('OPENAI_API_KEY', 'local')
    model = PrefixValueLLM(model_name='Qwen/Qwen3.5-35B-A3B',
        api_base='http://109.22.128.147:18600/v1',
        tokenizer_path='/cpfs01/models/Qwen/Qwen3.5-35B-A3B', alpha=1., proposal_temperature=1.,
        max_tokens=80000, mcmc_steps=0, sglang_dual_logprobs=True,
        direct_action_mode=False, action_prefill_mode=False,
        process_beta=4., process_stride=16, request_timeout_sec=120.)
    model.returned_budget = ReturnedTokenBudget(1000000000)
    model.native_generated_token_query = False
    model.configure_experience('', 1., 1.)
    model.process_task = 'Return one short valid JSON action that prints 4. No tools have run yet.'
    model.process_deadline = time.monotonic()+120
    requests = []
    async def response(resp):
        await resp.aread()
        rows = resp.json()
        if not isinstance(rows,list): rows=[rows]
        requests.append(dict(status=resp.status_code, requested_output=json.loads(resp.request.content)['sampling_params']['max_new_tokens'],
            rows=[r.get('meta_info',{}) for r in rows]))
        with (ROOT/'artifacts/prefix_value_remote147_native_rpc_round127_20261016.jsonl').open('a') as stream: stream.write(json.dumps(requests[-1])+'\n')
    model._client.event_hooks['response']=[response]
    prompt = ('Reply with one short JSON object with analysis, plan, commands '
        '(list of keystrokes and duration) and task_complete fields. '
        'The command must print 4. Keep reasoning short.')
    try:
        result = await model.continue_action_response(prompt=prompt, message_history=[],
            prefix_token_ids=model.tokenizer.encode('</think>\n',add_special_tokens=False).ids,prefix_proposal_logprobs=[0.]*len(model.tokenizer.encode('</think>\n',add_special_tokens=False).ids),prefix_base_logprobs=[0.]*len(model.tokenizer.encode('</think>\n',add_special_tokens=False).ids),
            prefix_target_logprobs=[0.]*len(model.tokenizer.encode('</think>\n',add_special_tokens=False).ids),max_new_tokens=80000-len(model.tokenizer.encode('</think>\n',add_special_tokens=False).ids),sampling_temperature=1.,seed=2026106101)
        records = model.process_records
        physical_output = sum(r['completion_tokens'] for request in requests for r in request['rows'])
        passed = bool(records) and result.extra['generation_status']=='complete'
        passed &= len(result.completion_token_ids)==physical_output+len(records)+len(model.tokenizer.encode('</think>\n',add_special_tokens=False).ids)
        for record in records:
            passed &= result.completion_token_ids[record['offset']+len(model.tokenizer.encode('</think>\n',add_special_tokens=False).ids)]==record['selected_token']
            passed &= record['guided_probabilities']==tilted_probabilities(
                record['base_log_probabilities'],record['process_values'],4.)
        proof=dict(passed=bool(passed),generation_status=result.extra['generation_status'],
            output_ids=result.completion_token_ids,content=result.content,reasoning=result.reasoning_content,
            records=records,requests=requests,physical_output_tokens=physical_output,
            charged_output_tokens=model.returned_budget.used,locally_sampled_tokens=len(records),
            scope='One live native response, 80k reply cap, fixed closing-thought input prefix and stride16 for interface proof only; not a claimed model-generated prefix; formal trials use stride256. No task verifier or environment.')
        (ROOT/'artifacts/prefix_value_remote147_native_proof_round127_20261016.json').write_text(json.dumps(proof,indent=2)+'\n')
        print(json.dumps({k:v for k,v in proof.items() if k not in ['requests','records','output_ids','reasoning','content']},indent=2))
    except BaseException as error:
        attempt=dict(error=dict(type=type(error).__name__,message=str(error)),records=model.process_records,requests=requests,charged_output_tokens=model.returned_budget.used,scope='Unfinished native interface attempt, not a task outcome')
        (ROOT/'artifacts/prefix_value_remote147_native_attempt_round127_20261016.json').write_text(json.dumps(attempt,indent=2)+'\n')
        raise
    finally:
        await model._client.aclose()


if __name__=='__main__':asyncio.run(main())
