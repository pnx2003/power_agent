"""Public post-action replay for the audit policy, with no hidden verifier input."""
import asyncio
import json
import time
from pathlib import Path
from types import SimpleNamespace

from power_agent.public_contract_audit_guide import PublicContractAuditGuide
from scripts.probe_repair_conditioned_public_replay import source_state
from scripts.run_research_expanded_boundary import ROOT,service


async def probe(host,m,source,payload,pair):
    model,tokenizer=service(host)
    template=next(c for c in m['cells'] if c['host']==host and c['arm']=='guide')
    kwargs=json.loads(Path(template['config']).read_text())['agents'][0]['kwargs']
    directory=ROOT/'artifacts'/f'public_contract_audit_replay_remote{host}';directory.mkdir(exist_ok=True)
    actor=PublicContractAuditGuide(logs_dir=directory,model_name=model,**kwargs)
    assert actor._mcmc_steps==0 and actor._experience_use_guide
    guide,references=actor._experience_context.select(payload['task'])
    actor._llm.configure_experience(guide,1.,1.)
    actor._sampling_deadline=time.monotonic()+240;actor._proposal_spent_sec=0.;actor._stage=0
    events_path=next(Path(source['job']).glob('*/agent/cumulative_mcmc_events.jsonl'))
    rows=[json.loads(line) for line in events_path.read_text().splitlines()]
    samples=[r for r in rows if r['event']=='sample'];previous=samples[-2]
    assert previous['pending_completion_after'] and not previous['terminal']
    command_output=previous['terminal_output']
    assistant=previous['response']
    if not isinstance(assistant,str):assistant=json.dumps(assistant)
    history=payload['public_actor_history_before_decision']+[
        dict(role='user',content=payload['current_user_input']),dict(role='assistant',content=assistant)]
    prompt=actor._get_completion_confirmation_message(command_output)+guide
    response=await actor._llm.continue_action_response(prompt=prompt,message_history=history,
        prefix_token_ids=[],prefix_base_logprobs=[],prefix_proposal_logprobs=[],prefix_target_logprobs=[],
        max_new_tokens=8192,sampling_temperature=1.,seed=2026110031)
    commands,complete,feedback,analysis,plan=actor._parse(response)
    assert response.extra['generation_status']=='complete' and not feedback.startswith('ERROR:')
    actor._decode_ledger.charge(len(response.completion_token_ids),True)
    assert actor.returned_budget.used==response.usage.completion_tokens
    assert actor._llm.experience_guide==guide
    saved=dict(task=payload['task'],prompt=prompt,response_content=response.content,
        reasoning_content=response.reasoning_content,commands=[c.keystrokes for c in commands],
        declared_complete=complete,feedback=feedback,guide_references=references)
    path=directory/'native_response.json';path.write_text(json.dumps(saved,indent=2)+'\n')
    return dict(host=host,model=model,valid_action=True,meaningful_commands=sum(bool(c.keystrokes.strip()) for c in commands),
        response_tokens=response.usage.completion_tokens,declared_complete=complete,
        response_path=str(path),all_returned_output_charged=True,critic_requests=0,candidate_tools_executed=0)


async def main():
    m=json.loads((ROOT/'artifacts/research_expanded_boundary_launch_20261011.json').read_text())
    source,payload,pair=source_state(m)
    rows=await asyncio.gather(*(probe(host,m,source,payload,pair) for host in (153,161)))
    out=dict(passed=True,probes=rows,source_job=source['job'],hidden_verifier_used_online=False,
        source_state_model=source['model_name'],counterfactual_Q_identified=False,benchmark_gain_claim=False,
        scope='Two native continuations on one retrospectively selected public post-action state;Q35 replay is not its on-policy state. No commands executed.')
    path=ROOT/'artifacts/public_contract_audit_native_replay_20261011.json'
    path.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))


if __name__=='__main__':asyncio.run(main())
