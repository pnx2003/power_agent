"""Check the new complete-action hook's native model protocol and accounting."""
import asyncio
import json
import time
from pathlib import Path
from types import SimpleNamespace

from power_agent.action_boundary_value_mh import ActionBoundaryValueMH
from scripts.run_tb21_v79_sampling import ROOT


async def probe(host, model_name=None, tokenizer_path=None,actor_class=ActionBoundaryValueMH):
    path=ROOT/'artifacts'/f'research-v1-value_mh-query-optimize-remote{host}-20261011.json'
    if not path.exists():
        path=ROOT/'artifacts/research-v1-value_mh-filter-js-from-html-remote152-20261011.json'
    spec=json.loads(path.read_text())['agents'][0]
    kwargs=spec['kwargs'];kwargs.update(proposal_token_multiplier=None,proposal_token_limit=32768,
        action_proposal_tokens=2048,public_value_lambda=2.)
    kwargs['api_base']=f'http://109.22.128.{host}:18600/v1'
    if tokenizer_path:
        kwargs['llm_kwargs']['tokenizer_path']=tokenizer_path
    if model_name:
        spec['model_name']=model_name
    directory=ROOT/'artifacts'/f'action_boundary_native_preflight_remote{host}'
    directory.mkdir(exist_ok=True)
    actor=actor_class(logs_dir=directory,model_name=spec['model_name'],**kwargs)
    actor._task_instruction='Write the integer 2 followed by a newline to /app/answer.txt. Then inspect the file.'
    actor._sampling_deadline=time.monotonic()+180
    actor._proposal_spent_sec=0.;actor._stage=0
    chat=SimpleNamespace(_model=actor._llm,messages=[dict(role='system',content=
        'You control a terminal. Return JSON with fields analysis, plan, commands '
        '(list of objects with keystrokes and duration), task_complete. '
        'Keep this simple next action short and executable.')])
    state=SimpleNamespace(turns=[],partial=None)
    actor._prepare_action_generation(state,chat._model,False)
    current=await chat._model.continue_action_response(prompt=actor._task_instruction,
        message_history=chat.messages,prefix_token_ids=[],prefix_base_logprobs=[],
        prefix_proposal_logprobs=[],prefix_target_logprobs=[],
        max_new_tokens=actor._action_domain_limit,sampling_temperature=1.,seed=2026101121)
    assert actor._eligible_action(current) is not None
    actor._decode_ledger.charge(len(current.completion_token_ids),True)
    selected=await actor._select_action_response(state,chat,actor._task_instruction,current,False)
    assert actor._action_attempts==1 and actor._action_timeouts==0
    assert actor._critic_requests==1 and actor._action_invalid==0
    auxiliary=sum(r.usage.completion_tokens for r in actor._aux_responses)
    assert current.usage.completion_tokens+auxiliary==actor.returned_budget.used
    result=dict(host=host,critic_backend=actor._public_value_score_backend,
        transport_version=actor.version(),selected_command=[c.keystrokes for c in actor._parse(selected)[0]],
        primary_tokens=current.usage.completion_tokens,auxiliary_tokens=auxiliary,
        total_returned_output=actor.returned_budget.used,critic_requests=actor._critic_requests,
        accepted=actor._action_accepts,domain_limit=actor._action_domain_limit,
        generation_ledger=actor._decode_ledger.summary(),candidate_tools_executed=0,
        scope='Synthetic next-action prompt; native model protocol and usage only. '
              'No environment tools executed and no benchmark gain claim.')
    return result


async def main():
    rows=await asyncio.gather(*(probe(h) for h in (145,152)))
    out=dict(passed=True,probes=rows)
    (ROOT/'artifacts/action_boundary_native_preflight_20261011.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out))


if __name__=='__main__':asyncio.run(main())
