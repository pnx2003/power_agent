"""Native feedback proposal at one existing observed public completion state."""
import asyncio
from datetime import datetime,timezone
import json
import time
from pathlib import Path
from types import SimpleNamespace

from power_agent.public_rrm_feedback_guide import PublicRRMFeedbackGuide
from scripts.probe_repair_conditioned_public_replay import source_state
from scripts.run_research_expanded_boundary import ROOT,service


async def probe(host,m,payload,actor_class=PublicRRMFeedbackGuide,directory_prefix='public_rrm_feedback_replay'):
    model,_=service(host)
    template=next(c for c in m['cells'] if c['host']==host and c['arm']=='guide')
    kwargs=json.loads(Path(template['config']).read_text())['agents'][0]['kwargs']
    directory=ROOT/'artifacts'/f'{directory_prefix}_remote{host}';directory.mkdir(exist_ok=True)
    actor=actor_class(logs_dir=directory,model_name=model,**kwargs)
    guide,_=actor._experience_context.select(payload['task']);actor._llm.configure_experience(guide,1.,1.)
    actor._task_instruction=payload['task'];actor._sampling_deadline=time.monotonic()+90
    actor._proposal_spent_sec=0.;actor._stage=0
    primary=SimpleNamespace(content=json.dumps(dict(analysis='The observed public state is complete.',
        plan='Confirm completion.',commands=[],task_complete=True)))
    chat=SimpleNamespace(messages=payload['public_actor_history_before_decision'])
    selected=await actor._select_action_response(None,chat,payload['current_user_input'],primary,True)
    commands,complete,feedback,_,_=actor._parse(selected)
    valid=selected is not primary and not feedback.startswith('ERROR:')
    assert actor.returned_budget.used==sum(r.usage.completion_tokens for r in actor._aux_responses)
    assert actor.returned_budget.used==actor._decode_ledger.critic_tokens+actor._decode_ledger.proposal_tokens
    path=directory/'native_response.json';path.write_text(json.dumps(dict(
        response_content=selected.content,commands=[c.keystrokes for c in commands],complete=complete,
        selected_reconsideration=valid),indent=2)+'\n')
    return dict(host=host,actor_model=model,selected_reconsideration=valid,declared_complete=complete,
        proposal_has_commands=bool(commands),commands_executed=False,critic_requests=actor._rrm_requests,
        critic_output_tokens=actor._rrm_returned_tokens,returned_output_tokens=actor.returned_budget.used,
        generation_ledger=actor._decode_ledger.summary(),future_guide_restored=actor._llm.experience_guide==guide,
        response_path=str(path),ledger_verified=True)


async def main():
    manifest=json.loads((ROOT/'artifacts/research_expanded_boundary_launch_20261011.json').read_text())
    source,payload,_=source_state(manifest)
    rows=await asyncio.gather(*(probe(h,manifest,payload) for h in (153,161)),return_exceptions=True)
    out=dict(at=datetime.now(timezone.utc).isoformat(),source_job=source['job'],
        probes=[r if isinstance(r,dict) else dict(error_type=type(r).__name__) for r in rows],
        passed=all(isinstance(r,dict) and r['selected_reconsideration'] and r['future_guide_restored'] for r in rows),
        hidden_reward_used_online=False,benchmark_gain_claim=False,
        scope='One retrospectively selected public Q36 state, also replayed on Q35; synthetic incumbent, candidate tools not executed, no counterfactual reward.')
    (ROOT/'artifacts/public_rrm_feedback_native_replay_20261011.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out),flush=True)


if __name__=='__main__':asyncio.run(main())
