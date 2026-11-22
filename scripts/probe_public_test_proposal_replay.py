"""Native isolated-check generation after an observed public completion state."""
import asyncio
import json
import time
from pathlib import Path
from types import SimpleNamespace

from power_agent.public_test_proposal_guide import PublicTestProposalGuide
from scripts.probe_repair_conditioned_public_replay import source_state
from scripts.run_research_expanded_boundary import ROOT,service


async def probe(host,m,source,payload,pair):
    model,tokenizer=service(host)
    template=next(c for c in m['cells'] if c['host']==host and c['arm']=='guide')
    kwargs=json.loads(Path(template['config']).read_text())['agents'][0]['kwargs']
    directory=ROOT/'artifacts'/f'public_test_proposal_replay_remote{host}';directory.mkdir(exist_ok=True)
    actor=PublicTestProposalGuide(logs_dir=directory,model_name=model,**kwargs)
    assert actor._mcmc_steps==0 and actor._experience_use_guide
    guide,_=actor._experience_context.select(payload['task']);actor._llm.configure_experience(guide,1.,1.)
    actor._task_instruction=payload['task'];actor._sampling_deadline=time.monotonic()+240
    actor._proposal_spent_sec=0.;actor._stage=0
    prior=json.loads((ROOT/'artifacts'/f'public_contract_audit_replay_remote{host}/native_response.json').read_text())
    primary=SimpleNamespace(content=prior['response_content'])
    selected=await actor._select_action_response(None,None,prior['prompt'],primary,True)
    assert selected is not primary
    commands,complete,feedback,analysis,plan=actor._parse(selected)
    assert commands and not feedback.startswith('ERROR:')
    assert actor.returned_budget.used==sum(r.usage.completion_tokens for r in actor._aux_responses)
    assert actor._decode_ledger.proposal_tokens==actor.returned_budget.used
    path=directory/'native_response.json';path.write_text(json.dumps(dict(response_content=selected.content,
        reasoning_content=selected.reasoning_content,commands=[c.keystrokes for c in commands]),indent=2)+'\n')
    return dict(host=host,model=model,valid_executable_public_audit=True,
        declared_complete=complete,output_tokens=selected.usage.completion_tokens,
        critic_requests=0,prior_primary_generation_charged_in_previous_replay_artifact=True,
        all_new_returned_output_charged=True,response_path=str(path),candidate_tools_executed=0)


async def main():
    m=json.loads((ROOT/'artifacts/research_expanded_boundary_launch_20261011.json').read_text())
    source,payload,pair=source_state(m);rows=await asyncio.gather(*(probe(h,m,source,payload,pair) for h in (153,161)))
    out=dict(passed=True,probes=rows,source_job=source['job'],source_state_model=source['model_name'],
        hidden_verifier_used_online=False,counterfactual_Q_identified=False,benchmark_gain_claim=False,
        scope='Two isolated native public-check generations from a retrospectively selectedQ36 post-action state. Q35 state is replayed, not on-policy. Commands not executed.')
    p=ROOT/'artifacts/public_test_proposal_native_replay_20261011.json';p.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))


if __name__=='__main__':asyncio.run(main())
