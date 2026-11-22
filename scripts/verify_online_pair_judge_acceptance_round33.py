"""One real-coordinator fixture: independent acceptance leaves actor RNG alone."""
import os
os.environ['LITELLM_LOCAL_MODEL_COST_MAP']='True'
os.environ['OPENAI_API_KEY']='offline-fixture-no-rpc'
import asyncio
import copy
from datetime import datetime,timezone
import json
import math
from pathlib import Path
import random
import time
from types import SimpleNamespace
import httpx
from power_agent.online_pair_judge_late_preaction_round33 import OnlinePairJudgeLatePreAction
from power_agent.diagnostic_experience_power import ReturnedTokenBudget
from power_agent.sampling_cost import DecodeLedger
from scripts.verify_shared_prefix_late_preaction_round31 import response,ModelFixture

ROOT=Path('/cpfs01/pnx/power_agent')


async def main():
    m=json.loads((ROOT/'artifacts/online_pair_judge_late_preaction_source_round33_20261012/driver-manifest.json').read_text())
    # Group9 is predetermined by the original membership/seed rule; no seed fit.
    row=next(r for r in m['trials']if r['public_instruction_group']==9)
    config=json.loads(Path(row['configuration']).read_text())
    actor=OnlinePairJudgeLatePreAction(logs_dir=ROOT/'artifacts/online_pair_judge_acceptance_fixture_round33_20261012',
        model_name=config['agent']['model_name'],**config['agent']['kwargs'])
    await actor._llm._client.aclose()
    events=[];actor._event=lambda kind,**values:events.append(dict(event=kind,**values))
    actor.returned_budget=ReturnedTokenBudget(8192);actor._decode_ledger=DecodeLedger(proposal_token_limit=32768)
    actor._sampling_deadline=time.monotonic()+510;deadline=actor._sampling_deadline
    actor._proposal_spent_sec=0.;actor._sample_serial=0
    actor._task_instruction='Retain actual preceding interactions and choose the next action.'
    actor._rng=random.Random(2026102691);actor_rng=actor._rng.getstate()
    primary=response('printf PRIMARY\n',5);proposal=response('printf PROPOSAL\n',7)
    model=ModelFixture(actor,proposal);model.api_base='http://fixture/v1';model.model_name=config['agent']['model_name']
    calls=[]
    def transport(request):
        wire=json.loads(request.content);calls.append(wire)
        public=json.loads(wire['messages'][1]['content'])
        winner=next(label for label,head in public['actions'].items()if 'PRIMARY'in json.dumps(head))
        return httpx.Response(200,json=dict(usage=dict(prompt_tokens=100,completion_tokens=13),
            choices=[dict(finish_reason='stop',message=dict(content=json.dumps({'winner':winner})))]))
    model._client=httpx.AsyncClient(transport=httpx.MockTransport(transport));actor._llm=model
    turns=[]
    for index in range(3):
        raw=response(f'printf PREFIX{index}\n',10);commands,complete,_,_,_=actor._parse(raw)
        turns.append(SimpleNamespace(response=raw,commands=commands,complete=complete,
            observation='Actual fixture public observation',terminal_output='',pending_completion_after=False,
            terminal=False,timeout_occurred=False))
    state=SimpleNamespace(turns=turns,partial=None);chat=SimpleNamespace(_model=model,messages=[])
    actor.returned_budget.charge(30);actor._decode_ledger.charge(30,True)
    actor._prepare_action_generation(state,model,False)
    actor.returned_budget.charge(5);actor._decode_ledger.charge(5,True)
    selected=await actor._select_action_response(state,chat,'same real fourth-response prefix',primary,False)
    selection=next(e for e in events if e['event']=='late_preaction_selection')
    assert selected is primary and selection['log_acceptance_ratio']==-1.
    assert selection['log_uniform']==math.log(random.Random(row['acceptance_selection_seed']).random())
    assert actor._rng.getstate()==actor_rng
    assert len(model.calls)==len(calls)==1
    assert model.calls[0]['seed']==(2026102691+1009+17)%(2**31-1)
    assert actor.returned_budget.used==55 and actor._pair_judge_records[0]['global_budget_charge']==13
    assert actor._sampling_deadline==deadline
    await model._client.aclose()
    old_logu=math.log(random.Random(2026102691).random())
    assert old_logu< -1 and selection['log_uniform']>= -1
    report=dict(at=datetime.now(timezone.utc).isoformat(),passed=True,real_coordinator_HTTPX_fixture=True,
        model_API_GPU_VM_actor_calls=0,selection_seed=row['acceptance_selection_seed'],
        prescribed_group=9,old_actor_acceptance_log_uniform=old_logu,
        actual_independent_acceptance_log_uniform=selection['log_uniform'],
        primary_preferred_negative_ratio=-1.,revised_selected='primary',old_fixed_draw_would_select='proposal',
        actor_rng_state_exactly_unchanged=True,proposal_generation_seed_unchanged=True,
        actual_paid_tokens=55,absolute_deadline_unchanged=True,
        all8_prescribed_draws=[dict(group=r['public_instruction_group'],selection_seed=r['acceptance_selection_seed'],
            log_uniform=r['prescribed_first_acceptance_log_uniform'],
            accepts_if_primary_preferred=r['prescribed_first_acceptance_log_uniform']< -1)for r in m['trials']],
        scope='Exploratory randomization correction after partial R32 readout; no preference calibration or reward-gain claim')
    target=ROOT/'artifacts/online_pair_judge_acceptance_offline_review_round33_20261012.json'
    target.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(artifact=str(target),passed=True,actual_independent_rejection=True,actor_rng_unchanged=True,model_VM_calls=0)))


if __name__=='__main__':asyncio.run(main())
