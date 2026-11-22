"""Native likelihood/accounting probe, without environment tools or reward."""
import asyncio
import json
import time
from pathlib import Path
from types import SimpleNamespace

from power_agent.base_reference_action_mh import BaseReferenceActionMH,reference_acceptance_ratio
from scripts.run_tb21_v79_sampling import ROOT


async def probe(host,model_name,tokenizer,actor_class=BaseReferenceActionMH,expected_critic_requests=1,state_turn_count=0):
    spec=json.loads((ROOT/'artifacts/research-v2-boundary_value-query-optimize-remote145-20261011.json').read_text())['agents'][0]
    kw=spec['kwargs'];kw.update(api_base=f'http://109.22.128.{host}:18600/v1',
        experience_use_guide=False,action_proposal_tokens=8192,
        action_score_timeout_sec=30.,experience_proposal_weight=.5)
    kw['llm_kwargs']['tokenizer_path']=tokenizer
    directory=ROOT/'artifacts'/f'base_reference_native_preflight_remote{host}'
    directory.mkdir(exist_ok=True)
    actor=actor_class(logs_dir=directory,model_name=model_name,**kw)
    actor._task_instruction='Write exactly 2 followed by a newline to /app/answer.txt. Then inspect that file.'
    actor._proposal_guide='\n\nFrozen general experience: use printf for exact file contents; inspect the written file before claiming completion.\n'
    actor._sampling_deadline=time.monotonic()+240;actor._proposal_spent_sec=0.;actor._stage=0
    example=dict(analysis='inspect state',plan='write and inspect',
        commands=[dict(keystrokes="printf '2\\n' > /app/answer.txt\ncat /app/answer.txt\n",duration=.5)],task_complete=False)
    chat=SimpleNamespace(_model=actor._llm,messages=[dict(role='system',content=
        'You control a terminal. Return a JSON object using exactly this response '
        'structure: '+json.dumps(example)+'. Every command must contain the '
        'keystrokes field with the exact shell input ending in a newline, and '
        'the duration field with seconds to wait. Keep the next action short. '
        'The proposed commands have not run yet, so task_complete is false.')])
    state=SimpleNamespace(turns=[None]*state_turn_count,partial=None)
    actor._prepare_action_generation(state,chat._model,False)
    primary=await chat._model.continue_action_response(prompt=actor._task_instruction,
        message_history=chat.messages,prefix_token_ids=[],prefix_base_logprobs=[],
        prefix_proposal_logprobs=[],prefix_target_logprobs=[],max_new_tokens=2048,
        sampling_temperature=1.,seed=2026101161)
    assert actor._eligible_action(primary) is not None
    actor._decode_ledger.charge(len(primary.completion_token_ids),True)
    # Cover BOTH mixture components without spending a benchmark trial slot.
    results=[]
    for component,draw in [('memory',.1),('original',.9)]:
        actor._rng=SimpleNamespace(random=lambda:draw)
        candidate=await actor._generate_action_candidate(chat,actor._task_instruction,2026101162,primary)
        actor._aux_responses.append(candidate)
        actor._decode_ledger.charge(actor._candidate_output_tokens(candidate),False)
        diagnostic=dict(host=host,component=component,
            generation_status=candidate.extra.get('generation_status'),
            returned_tokens=len(candidate.completion_token_ids),
            parsed_feedback=actor._parse(candidate)[2],
            eligible=actor._eligible_action(candidate) is not None)
        print(json.dumps(diagnostic),flush=True)
        assert diagnostic['eligible']
        assert candidate.extra['reference_proposal_component']==component
        assert actor._llm.experience_guide==''
        await actor._prepare_action_density(chat,actor._task_instruction,primary,candidate)
        ratio=actor._action_log_ratio(primary,candidate,[.4,.6])
        results.append(dict(component=component,**actor._action_density,
            log_acceptance_ratio=ratio,current_tokens=len(primary.completion_token_ids),
            candidate_tokens=actor._candidate_output_tokens(candidate),
            reused_original_reasoning_tokens=candidate.extra['reference_reasoning_anchor_tokens'],
            density_requests=actor._density_requests))
    actor._rng=SimpleNamespace(random=lambda:.1)
    selected=await actor._select_action_response(state,chat,actor._task_instruction,primary,False)
    assert actor._action_attempts==1 and actor._critic_requests==expected_critic_requests
    assert actor._action_invalid==0 and actor._action_timeouts==0
    assert primary.usage.completion_tokens+sum(r.usage.completion_tokens for r in actor._aux_responses)==actor.returned_budget.used
    assert actor._decode_ledger.incumbent_tokens+actor._decode_ledger.proposal_tokens+actor._critic_completion_tokens==actor.returned_budget.used
    return dict(host=host,model_name=model_name,actor_version=actor.version(),
        critic_backend=actor._public_value_score_backend,components=results,
        diagnostic_values=[.4,.6],public_value_lambda=actor._public_value_lambda,
        returned_tokens=actor.returned_budget.used,
        all_recorded_prompt_tokens=primary.usage.prompt_tokens+sum(r.usage.prompt_tokens for r in actor._aux_responses),
        density_requests=actor._density_requests,critic_requests=actor._critic_requests,
        selected_reuses_original_reasoning=selected.completion_token_ids[:actor._reasoning_anchor(primary)]==primary.completion_token_ids[:actor._reasoning_anchor(primary)],
        full_pipeline_accepted=actor._action_accepts,candidate_tools_executed=0,
        generation_ledger=actor._decode_ledger.summary(),
        scope='Synthetic native density protocol and complete returned usage. No benchmark reward or environment action.')


async def main():
    rows=await asyncio.gather(
        probe(153,'openai/Qwen/Qwen3.6-35B-A3B','/cpfs01/pnx/models/Qwen/Qwen3.6-35B-A3B'),
        probe(161,'openai/Qwen/Qwen3.5-35B-A3B','/cpfs01/models/Qwen/Qwen3.5-35B-A3B'))
    out=dict(passed=True,probes=rows)
    (ROOT/'artifacts/base_reference_native_preflight_20261011.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out))


if __name__=='__main__':asyncio.run(main())
