"""Actual adapter+HTTP wire fixture; no network/model/VM, no hidden labels."""
import os
os.environ['LITELLM_LOCAL_MODEL_COST_MAP']='True'
os.environ['OPENAI_API_KEY']='offline-fixture-no-rpc'
import asyncio
import copy
from datetime import datetime,timezone
import json
from pathlib import Path
import random
import time
from types import SimpleNamespace
import httpx

from power_agent.online_pair_judge_late_preaction_round32 import OnlinePairJudgeLatePreAction
from power_agent.diagnostic_experience_power import ReturnedTokenBudget
from power_agent.sampling_cost import DecodeLedger
from scripts.verify_shared_prefix_late_preaction_round31 import response,ModelFixture

ROOT=Path('/cpfs01/pnx/power_agent')


async def main():
    path=ROOT/'artifacts/single_tail_q36_configs_round26_20261012/single-tail-heldout-task_000004_aeddda76-full_guide-q36-round26-20261012.json'
    config=json.loads(path.read_text());kwargs=dict(config['agent']['kwargs'])
    for key in ('selector_mode','protocol_seconds','scorer_token_reserve','selection_seed'):kwargs.pop(key,None)
    template=OnlinePairJudgeLatePreAction(logs_dir=ROOT/'artifacts/online_pair_judge_constructor_round32_20261012',
        model_name=config['agent']['model_name'],**kwargs)
    await template._llm._client.aclose()
    records=[]
    for mode,orientation in [('accepted',0),('swapped',1),('invalid',0),('partial',0)]:
        # Select two predetermined seeds with the prescribed opposite A/B layouts;
        # this is fixture coverage, not an actor seed search.
        seed=next(s for s in (2026103202,2026103203,2026103204,2026103205)
            if random.Random(s).getrandbits(1)==orientation)
        actor=copy.copy(template);events=[];actor._event=lambda kind,**values:events.append(dict(event=kind,**values))
        actor.returned_budget=ReturnedTokenBudget(8192);actor._decode_ledger=DecodeLedger(proposal_token_limit=32768)
        actor._sampling_deadline=time.monotonic()+510;deadline=actor._sampling_deadline
        actor._proposal_spent_sec=0.;actor._action_generation_serial=0;actor._sample_serial=0
        actor._action_attempts=actor._action_accepts=actor._action_invalid=actor._action_timeouts=0
        actor._late_consumed=actor._late_armed=False;actor._late_score_seconds=0.;actor._late_scores=None
        actor._late_scorer_error=None;actor._aux_responses=[];actor._pair_judge_records=[]
        actor._pair_judge_seed=seed;actor._late_scorer=actor._judge_pair;actor._rng=random.Random(2026102691)
        actor._task_instruction='Keep the actual first three effects; execute only the selected fourth command.'
        primary=response('printf PRIMARY\n',1024);proposal=response('printf PROPOSAL\n',1024)
        model=ModelFixture(actor,proposal);model.api_base='http://fixture/v1';model.model_name='openai/original-Q36'
        requests=[]
        def transport(request):
            wire=json.loads(request.content);requests.append(wire)
            assert request.url.path=='/v1/chat/completions'
            assert wire['max_tokens']==256 and wire['temperature']==0.
            assert wire['chat_template_kwargs']=={'enable_thinking':False}
            assert not any(k in wire for k in ('logprobs','top_logprobs','token_ids_logprob','return_logprob'))
            public=json.loads(wire['messages'][1]['content'])
            assert set(public)=={'instruction','public_history','actions','future_continuation_policy','common_resources_after_both_paid_action_responses'}and len(public['public_history'])==3
            resources=public['common_resources_after_both_paid_action_responses']
            assert resources['actual_returned_tokens_remaining']==2048
            assert resources['conservative_future_token_floor']==1792 and resources['publication_reserve_seconds']==90.
            assert all('fourth_feedback'not in row for row in public['public_history'])
            winner=next(label for label,head in public['actions'].items()if 'PROPOSAL'in json.dumps(head))
            content=json.dumps({'winner':winner})if mode!='invalid'else '{broken-json'
            return httpx.Response(200,json=dict(usage=dict(prompt_tokens=1100,completion_tokens=256,
                prompt_tokens_details=dict(cached_tokens=100)),choices=[dict(finish_reason='length'if mode=='partial'else'stop',message=dict(content=content))]))
        model._client=httpx.AsyncClient(transport=httpx.MockTransport(transport))
        actor._llm=model;chat=SimpleNamespace(_model=model,messages=[dict(role='system',content='original')])
        turns=[]
        for index in range(3):
            raw=response(f'printf PREFIX{index+1}\n',1);commands,complete,_,_,_=actor._parse(raw)
            turns.append(SimpleNamespace(response=raw,commands=commands,complete=complete,
                observation=f'Actual fixture prefix{index+1} observation',terminal_output='',
                pending_completion_after=False,terminal=False,timeout_occurred=False))
        state=SimpleNamespace(turns=turns,partial=None)
        actor.returned_budget.charge(4096);actor._decode_ledger.charge(4096,True)
        actor._prepare_action_generation(state,model,False)
        assert actor._action_domain_limit==1408  # (4096-1024-256)//2 frozen before primary
        actor.returned_budget.charge(1024);actor._decode_ledger.charge(1024,True)
        selected=await actor._select_action_response(state,chat,'unchanged fourth prompt',primary,False)
        assert len(model.calls)==1 and len(requests)==1
        assert selected is(proposal if mode in ('accepted','swapped')else primary)
        assert actor.returned_budget.used==6400 and actor._decode_ledger.proposal_tokens==1280
        assert len(actor._aux_responses)==2 and actor._aux_responses[-1].usage.completion_tokens==256
        # The selected tail may consume only the original remaining allowance.
        allowance=actor.returned_budget.allowance(80000)
        assert allowance==1792;actor.returned_budget.charge(allowance);actor._decode_ledger.charge(allowance,True)
        assert actor.returned_budget.used==8192 and actor._sampling_deadline==deadline
        judge=actor._pair_judge_records[0]
        assert judge['global_budget_charge']==judge['actual_completion_tokens']==256
        assert judge['presentation_original_indices']==([1,0]if orientation else[0,1])
        records.append(dict(mode=mode,presentation_seed=seed,presentation=judge['presentation_original_indices'],
            selected='proposal'if selected is proposal else'primary',global_returned_tokens=8192,
            prefix=4096,primary=1024,proposal=1024,judge=256,tail=1792,judge_charged_once=True,
            invalid_or_partial_primary_protected=mode in ('invalid','partial'),judge_requests=1,
            clock_unchanged=True,judge_record=judge))
        await model._client.aclose()
    target=ROOT/'artifacts/online_pair_judge_late_preaction_offline_review_round32_20261012.json'
    report=dict(at=datetime.now(timezone.utc).isoformat(),passed=True,actual_constructor=True,
        model_API_GPU_VM_actor_calls=0,actual_HTTPX_wire_fixture=True,global_cap=8192,
        reserved_before_primary=dict(judge=256,finishing=1024,proposal_max=2048),cases=records,
        same_native_hooks_as_passed_R31=True,mathematical_scope='Pair-measurable preference; no global potential, stationary law or full-budget gain certificate')
    target.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(artifact=str(target),passed=True,actual_constructor=True,actual_HTTPX_fixture=True,model_API_VM_calls=0)))


if __name__=='__main__':asyncio.run(main())
