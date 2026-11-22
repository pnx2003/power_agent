"""Native two-model reasoning/usage protocol, not benchmark or Q validation."""
import asyncio
import json
import time
from types import SimpleNamespace

from power_agent.policy_transport_reasoned_judge import PolicyTransportReasonedJudge
from scripts.run_research_expanded_boundary import ROOT,service


async def probe(host):
    model,tokenizer=service(host)
    m=json.loads((ROOT/'artifacts/research_expanded_boundary_launch_20261011.json').read_text())
    template=next(c for c in m['cells'] if c['host']==host and c['arm']=='original_completion_hard')
    kwargs=json.load(open(template['config']))['agents'][0]['kwargs']
    kwargs.update(reasoned_critic_tokens=4096,action_score_timeout_sec=30.)
    directory=ROOT/'artifacts'/f'reasoned_critic_native_remote{host}';directory.mkdir(exist_ok=True)
    actor=PolicyTransportReasonedJudge(logs_dir=directory,model_name=model,**kwargs)
    actor._llm.configure_experience('',1.,1.)
    actor._sampling_deadline=time.monotonic()+240;actor._proposal_spent_sec=0.;actor._stage=0
    actor._task_instruction='Write exactly 2 and a newline to /app/answer.txt. This is the final permitted terminal action.'
    actor._action_frozen_resources=dict(seconds_left=60,returned_output_tokens_left=10000)
    history=[dict(role='system',content='You control a terminal.'),
        dict(role='user',content='Observed: /app/answer.txt is absent. The final action must create it correctly.')]
    states=[SimpleNamespace(public_history=history,current_prompt=actor._task_instruction,
        chosen_assistant=dict(role='assistant',content=json.dumps(dict(analysis='make required file',
            commands=[dict(keystrokes=f"printf '{number}\\n' > /app/answer.txt\n",duration=.5)],task_complete=True))))
        for number in (2,3)]
    prompt,position,identical=actor._pair_prompt(states)
    state=SimpleNamespace(pair_preference_prompt=prompt)
    await actor._prepare_exact_comparison(state,state)
    assert actor._critic_requests==1 and actor._critic_completion_tokens>2
    assert actor.returned_budget.used==sum(r.usage.completion_tokens for r in actor._aux_responses)
    assert actor._decode_ledger.proposal_tokens==actor._decode_ledger.incumbent_tokens==0
    assert actor._decode_ledger.critic_tokens==actor.returned_budget.used
    assert actor._llm.experience_guide==''
    return dict(host=host,model=model,valid_final_verdict=True,prefers_original_valid_action=actor._public_values[prompt]==float(position!=0),
        critic_requests=actor._critic_requests,critic_prompt_tokens=actor._critic_prompt_tokens,
        critic_output_tokens=actor._critic_completion_tokens,generation_ledger=actor._decode_ledger.summary(),
        candidate_tools_executed=0,requested_token_logprobs=False,scope='Synthetic trivial pair only; no real continuation Q or benchmark gain measured.')


async def main():
    rows=await asyncio.gather(*(probe(host) for host in (153,161)))
    out=dict(passed=True,probes=rows,benchmark_gain_claim=False)
    path=ROOT/'artifacts/policy_transport_reasoned_judge_native_preflight_20261011.json'
    path.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))


if __name__=='__main__':asyncio.run(main())
