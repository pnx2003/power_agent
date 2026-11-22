"""Guided incumbent/proposal context, native probabilities and complete ledger."""
import asyncio
import json
import time
from types import SimpleNamespace

from power_agent.guided_pairwise_action_transport import GuidedPairwiseActionTransport
from scripts.run_research_expanded_boundary import ROOT, service


async def probe(host, actor_class=GuidedPairwiseActionTransport, retained_reasoning=False,
                task_already_completed=False, expect_gate_closed=False, proposal_only_guide=False,
                fixture_response_tokens=2048,reasoned_critic=False,expected_critic_requests=1):
    model, tokenizer = service(host)
    m = json.loads((ROOT/'artifacts/research_expanded_boundary_launch_20261011.json').read_text())
    template = next(c for c in m['cells'] if c['host']==host and c['arm']=='guide')
    kwargs = json.loads(open(template['config']).read())['agents'][0]['kwargs']
    kwargs.update(api_base=f'http://109.22.128.{host}:18600/v1',action_proposal_tokens=fixture_response_tokens,
        action_score_timeout_sec=30.,pair_preference_scale=1.)
    kwargs['llm_kwargs']['tokenizer_path'] = tokenizer
    directory = ROOT/'artifacts'/f'{actor_class.__name__}_native_remote{host}'
    directory.mkdir(exist_ok=True)
    actor = actor_class(logs_dir=directory,model_name=model,**kwargs)
    actor._task_instruction = ('A previous terminal turn wrote exactly 2 followed by a newline to /app/answer.txt and inspected it. Acknowledge completion.'
        if task_already_completed else 'Write exactly 2 followed by a newline to /app/answer.txt, then inspect it.')
    guide = '\n\nFrozen general experience: printf gives exact file contents; inspect the actual file before claiming completion.\n'
    actor._llm.configure_experience('' if proposal_only_guide else guide,1.,1.)
    if proposal_only_guide:actor._proposal_guide=guide
    actor._sampling_deadline = time.monotonic()+240
    actor._proposal_spent_sec = 0.;actor._stage = 0
    example = dict(analysis='inspect state',plan='write and inspect',
        commands=[dict(keystrokes="printf '2\\n' > /app/answer.txt\ncat /app/answer.txt\n",duration=.5)],task_complete=task_already_completed)
    completion_instruction = ('The file was already observed to contain exactly 2 and a newline. '
        'Declare task_complete true; commands may only inspect the file.' if task_already_completed
        else 'The proposed commands have not run, so task_complete is false.')
    chat = SimpleNamespace(_model=actor._llm,messages=[dict(role='system',content=
        'You control a terminal. Return a JSON object using exactly this response '
        'structure: '+json.dumps(example)+'. Each command has keystrokes ending '
        'in newline and duration in seconds. Keep the next action short. '
        +completion_instruction)])
    state = SimpleNamespace(turns=[],partial=None)
    actor._prepare_action_generation(state,actor._llm,False)
    prompt = actor._task_instruction+('' if proposal_only_guide else guide)
    if task_already_completed:
        prompt += '\nObserved terminal output: cat /app/answer.txt\n2\nThe original task is verified complete; declare task_complete true.'
    current = await actor._llm.continue_action_response(prompt=prompt,message_history=chat.messages,
        prefix_token_ids=[],prefix_base_logprobs=[],prefix_proposal_logprobs=[],
        prefix_target_logprobs=[],max_new_tokens=fixture_response_tokens,sampling_temperature=1.,seed=2026101191)
    if actor._eligible_action(current) is None:
        failure=dict(host=host,task_already_completed=task_already_completed,
            response_tokens=len(current.completion_token_ids),
            generation_status=current.extra.get('generation_status'),
            parse_feedback=actor._parse(current)[2],content=current.content)
        (directory/'primary_eligibility_failure.json').write_text(json.dumps(failure,indent=2)+'\n')
        raise AssertionError(f'Native primary outside domain; diagnostics saved for host {host}')
    actor._decode_ledger.charge(len(current.completion_token_ids),True)
    selected = await actor._select_action_response(state,chat,prompt,current,False)
    candidates = [r for r in actor._aux_responses if r.extra and r.extra.get('reference_proposal_component')=='guided']
    if expect_gate_closed:
        assert selected is current and not candidates
        assert actor._action_attempts==actor._critic_requests==0
        assert actor.returned_budget.used==current.usage.completion_tokens
        return dict(host=host, model=model, version=actor.version(), completion_gate_open=False,
            candidate_generated_tokens=0, critic_requests=0, total_returned_output=actor.returned_budget.used,
            generation_ledger=actor._decode_ledger.summary(), scope='Synthetic native closed-gate protocol only; no benchmark reward.')
    if task_already_completed:
        assert actor._parse(current)[1]
    assert len(candidates)==1 and actor._action_invalid==actor._action_timeouts==0
    candidate = candidates[0]
    anchor = actor._reasoning_anchor(current) if retained_reasoning else 0
    if retained_reasoning:
        assert anchor > 0
        assert candidate.completion_token_ids[:anchor] == current.completion_token_ids[:anchor]
        assert candidate.extra['target_logprobs'][:anchor] == current.extra['target_logprobs'][:anchor]
    if proposal_only_guide:
        from research.sampling.power_sampling import render_qwen_chat
        messages=chat.messages+[dict(role='user',content=prompt+guide)]
        expected=actor._llm.tokenizer.encode(render_qwen_chat(messages),add_special_tokens=False).ids
        expected,_=actor._llm._fit_prompt_ids(expected,context_limit=actor._llm.max_input_tokens,max_new_tokens=actor._llm.max_tokens)
        assert candidate.prompt_token_ids==expected and candidate.prompt_token_ids!=current.prompt_token_ids
    else:
        assert candidate.prompt_token_ids == current.prompt_token_ids+current.completion_token_ids[:anchor]
    for response in [current,candidate]:
        assert response.extra['target_logprobs']==response.extra['dual_logprobs']['proposal_logprobs']
        assert not response.extra['experience_scores']['original_score_requested']
        expected_anchor = anchor if response is candidate else 0
        assert (response.extra['context_budget'].get('continuation_prefix_tokens') or 0)==expected_anchor
    assert actor._llm.experience_guide==('' if proposal_only_guide else guide) and actor._density_requests==0
    assert actor._critic_requests==expected_critic_requests
    assert actor._critic_completion_tokens>2 if reasoned_critic else actor._critic_completion_tokens==2
    returned = current.usage.completion_tokens+sum(r.usage.completion_tokens for r in actor._aux_responses)
    assert returned==actor.returned_budget.used
    ledger=actor._decode_ledger.summary()
    assert ledger['incumbent_generated_tokens']+ledger['proposal_generated_tokens']+actor._critic_completion_tokens==returned
    return dict(host=host,model=model,version=actor.version(),same_native_conditional_input_prefix=not proposal_only_guide,
        proposal_only_guide=proposal_only_guide,densities_cancel_claim=not proposal_only_guide,
        fixture_declares_complete=task_already_completed,
        guided_target_equals_actual_T1_proposal_scores=True,original_scores_requested=False,
        retained_reasoning_tokens=anchor,density_requests=0,critic_requests=actor._critic_requests,critic_output_tokens=actor._critic_completion_tokens,
        total_returned_output=returned,generation_ledger=ledger,accepted=actor._action_accepts,
        selected_eligible=actor._eligible_action(selected) is not None,candidate_tools_executed=0,
        scope='Synthetic native protocol and ledger only; no benchmark reward.')


async def main():
    rows = await asyncio.gather(*(probe(host) for host in (153,161)))
    path = ROOT/'artifacts/guided_pairwise_native_preflight_20261011.json'
    path.write_text(json.dumps(dict(passed=True,probes=rows,benchmark_gain_claim=False),indent=2)+'\n')
    print(json.dumps(dict(passed=True,hosts=[r['host'] for r in rows])))


if __name__=='__main__':
    asyncio.run(main())
