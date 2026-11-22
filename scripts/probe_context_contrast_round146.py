"""Local live transport/one-path proof, separate from scored task trials."""
import asyncio
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),'/cpfs01/pnx/terminal-bench-2-1']
from power_agent.context_contrast_agent_round146 import ContextContrastLLM
from power_agent.diagnostic_experience_power import ReturnedTokenBudget
from scripts.shared_endpoint_actor_reservations import acquire,release

ART=ROOT/'artifacts';STATE=ART/'context_contrast_live_proof_round146_20261016.json'

def save(data):
    data['at']=datetime.now(timezone.utc).isoformat();tmp=STATE.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2)+'\n');tmp.replace(STATE)

async def main():
    state=dict(pid=os.getpid(),phase='waiting_one_local_slot',requests=0,responses=0,known_input_tokens=0,known_output_tokens=0,cases=[])
    save(state);claim=None
    while claim is None:
        claim=acquire('http://127.0.0.1:18610/v1',1,'context-contrast-runtime-round146','prefix-value-interface-proof')
        if claim is None:await asyncio.sleep(5)
    os.environ.setdefault('OPENAI_API_KEY','local');state['phase']='running_fixed_archived_contexts';save(state)
    study=json.loads((ART/'prefix_value_study_round128_20261016.json').read_text())
    rows=sorted([r for r in study['records'] if '127.0.0.1' in r['endpoint'] and r['arm']=='process_value' and r['official_valid']],key=lambda r:r['task'])[:3]
    state['selection']='First three alphabetical locally completed method tasks, independent of success/failure and changed-token counts.'
    try:
        for row in rows:
            model=ContextContrastLLM(model_name='Qwen/Qwen3.5-35B-A3B',api_base='http://127.0.0.1:18610/v1',
                tokenizer_path='/cpfs01/models/Qwen/Qwen3.5-35B-A3B',alpha=1.,proposal_temperature=1.,max_tokens=80000,mcmc_steps=0,
                sglang_dual_logprobs=True,direct_action_mode=False,action_prefill_mode=False,process_beta=4.,process_stride=64,request_timeout_sec=120.)
            model.returned_budget=ReturnedTokenBudget(1000000000);model.native_generated_token_query=False
            model.configure_experience('',1.,1.)
            model.process_task=(Path('/cpfs01/pnx/terminal-bench-2-1/tasks')/row['task']/'instruction.md').read_text()
            model.process_deadline=time.monotonic()+180
            async def request_hook(request):
                state['requests']+=1;save(state)
            async def response_hook(response):
                await response.aread();response.raise_for_status();data=response.json();rs=data if isinstance(data,list) else [data]
                state['responses']+=1
                state['known_input_tokens']+=sum(r['meta_info']['prompt_tokens'] for r in rs)
                state['known_output_tokens']+=sum(r['meta_info']['completion_tokens'] for r in rs)
                with (ART/'context_contrast_live_rpc_round146_20261016.jsonl').open('a') as stream:
                    stream.write(json.dumps(dict(task=row['task'],payload=json.loads(response.request.content),response=data))+'\n')
                save(state)
            model._client.event_hooks.update(request=[request_hook],response=[response_hook])
            events=Path(row['outcome']).parent/'agent/cumulative_mcmc_events.jsonl'
            root=next(e for line in events.open() if (e:=json.loads(line)).get('event')=='root_snapshot')
            before=state['known_output_tokens']
            try:
                result=await model.continue_action_response(prompt=root['root_prompt'],message_history=[],prefix_token_ids=[],prefix_proposal_logprobs=[],prefix_base_logprobs=[],prefix_target_logprobs=[],
                    max_new_tokens=130,sampling_temperature=1.,seed=2026106101)
                assert model.returned_budget.used==state['known_output_tokens']-before==len(result.completion_token_ids)+model.short_context_score_tokens
                for decision in model.process_records:
                    assert result.completion_token_ids[decision['offset']]==decision['selected_token']
                state['cases'].append(dict(task=row['task'],passed=True,output_ids=result.completion_token_ids,decisions=model.process_records,
                    physical_output_tokens=state['known_output_tokens']-before,charged_output_tokens=model.returned_budget.used,short_context_score_tokens=model.short_context_score_tokens,
                    generation_status=result.extra['generation_status']))
            finally:await model._client.aclose()
        state['phase']='complete';state['passed']=any(c['decisions'] for c in state['cases'])
        state['scope']='Three capped130-token transport probes of archived initial public states. No task executions, scores, alternate tails, policy efficacy claim, or change to original80k formal task cap.'
        save(state)
    except BaseException as error:
        state.update(phase='error',error=dict(type=type(error).__name__,message=str(error)));save(state);raise
    finally:release(claim['token'],'full_support_live_proof_finished')

if __name__=='__main__':asyncio.run(main())
