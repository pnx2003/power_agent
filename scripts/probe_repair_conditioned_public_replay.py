"""Replay a fixed public decision state; no live tools or hidden verifier input."""
import asyncio
import json
import time
from pathlib import Path
from types import SimpleNamespace

from power_agent.repair_conditioned_ordinal_transport import RepairConditionedOrdinalTransport
from scripts.run_research_expanded_boundary import ROOT,service


def source_state(m):
    cell=next(c for c in m['cells'] if c['arm']=='original_completion_hard' and c['host']==153
        and c['task']=='nginx-request-logging' and c['seed']==2026102001)
    path=next(Path(cell['job']).glob('*/agent/cumulative_mcmc_events.jsonl'))
    rows=[json.loads(line) for line in path.read_text().splitlines()]
    pair=next(row for row in rows if row['event']=='guided_pair_scoring_input')
    body=pair['scoring_prompt'].split('<|im_start|>user\n',1)[1].rsplit('\n<|im_end|>\n<|im_start|>assistant',1)[0]
    return cell,json.loads(body),pair


async def probe(host,m,source,payload,pair):
    model,tokenizer=service(host)
    template=next(c for c in m['cells'] if c['host']==host and c['arm']=='original_completion_hard')
    kwargs=json.load(open(template['config']))['agents'][0]['kwargs']
    kwargs.update(reasoned_critic_tokens=4096,action_score_timeout_sec=30.)
    directory=ROOT/'artifacts'/f'repair_public_replay_remote{host}';directory.mkdir(exist_ok=True)
    actor=RepairConditionedOrdinalTransport(logs_dir=directory,model_name=model,**kwargs)
    actor._llm.configure_experience('',1.,1.)
    actor._sampling_deadline=time.monotonic()+240;actor._proposal_spent_sec=0.;actor._stage=0
    actor._task_instruction=payload['task'];actor._action_domain_limit=8192
    actor._action_frozen_resources=payload['resources_frozen_before_candidate_generation']
    actor._proposal_guide,_=actor._experience_context.select(payload['task'])
    primary_key='candidate_B_assistant_message_if_selected' if pair['canonical_proposed_position']==0 else 'candidate_A_assistant_message_if_selected'
    primary=SimpleNamespace(content=payload[primary_key]['content'],reasoning_content=None)
    chat=SimpleNamespace(_model=actor._llm,messages=payload['public_actor_history_before_decision'])
    prompt=payload['current_user_input'];state=SimpleNamespace(turns=[])
    candidate=await actor._generate_action_candidate(chat,prompt,2026110090,primary)
    actor._aux_responses.append(candidate);actor._decode_ledger.charge(len(candidate.completion_token_ids),False)
    action=actor._eligible_action(candidate);assert action is not None
    primary_action=actor._parse(primary)[:2]
    states=[actor._action_value_state(state,chat,prompt,response,act)
        for response,act in [(primary,primary_action),(candidate,action)]]
    ready=await actor._prepare_action_comparison(chat,prompt,primary,candidate,states)
    assert actor._llm.experience_guide=='' and actor._density_requests==0
    assert actor.returned_budget.used==sum(r.usage.completion_tokens for r in actor._aux_responses)
    (directory/'candidate_response.json').write_text(json.dumps(dict(content=candidate.content,
        generation_status=candidate.extra['generation_status'],proposal_conditions_on_primary=True),indent=2)+'\n')
    return dict(host=host,model=model,valid_candidate=True,proposal_conditions_on_primary=True,
        original_future_guide_empty=True,density_requests=0,reasoned_comparison_ready=ready,
        selected='proposal' if ready else 'primary',candidate_task_complete=action[1],
        critic_requests=actor._critic_requests,critic_output_tokens=actor._critic_completion_tokens,
        generation_ledger=actor._decode_ledger.summary(),total_returned_output=actor.returned_budget.used,
        candidate_response=str(directory/'candidate_response.json'),candidate_tools_executed=0)


async def main():
    m=json.loads((ROOT/'artifacts/research_expanded_boundary_launch_20261011.json').read_text())
    source,payload,pair=source_state(m)
    rows=await asyncio.gather(*(probe(host,m,source,payload,pair) for host in (153,161)))
    out=dict(passed=True,source_job=source['job'],source_state_model=source['model_name'],probes=rows,
        selection='Mechanism probe chosen after offline failed-run diagnosis. Not held out; both models receive identical public state, not Q35 on-policy history.',
        hidden_verifier_used_as_model_input=False,candidate_tools_executed=0,
        real_counterfactual_Q_measured=False,benchmark_gain_claim=False,
        scope='Native conditional proposal, original context restoration and charged reasoned comparison on one fixed recorded public state.')
    path=ROOT/'artifacts/repair_conditioned_public_replay_preflight_20261011.json'
    path.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))


if __name__=='__main__':asyncio.run(main())
