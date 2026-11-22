"""Validate collector head budgets/hook with persisted real native responses.

No actor or environment is launched. Stub actors exercise only synchronization
and accounting; this is not a native VM or model-policy equivalence test.
"""
import asyncio,importlib.util,json,sys,time
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0,'/cpfs01/pnx/power_agent')
from scripts.paired_external_collection_support import ROOT,head_module
from harbor.llms.base import LLMResponse
from harbor.models.metric import UsageInfo
from power_agent.diagnostic_experience_power import ReturnedTokenBudget,TotalDecodeExhausted

DIRECTORY=ROOT/'artifacts/paired_guide_collection_20261011/distribution-search-pair-mechanism-retry1-20261011'

def native_response(raw):
    fields=dict(raw)
    fields['usage']=UsageInfo.model_validate(fields['usage']) if fields.get('usage') else None
    return LLMResponse(**fields)

def actor(prefix=13068,limit=131072):
    budget=ReturnedTokenBudget(limit);budget.used=prefix
    a=SimpleNamespace(returned_budget=budget,_llm=SimpleNamespace(returned_budget=budget),
        _sampling_deadline=time.monotonic()+30,collection={},_collection_save=lambda:None)
    return a

async def main():
    history=json.loads((DIRECTORY/'secondary/public-history.json').read_text())
    response=native_response(history[4]['response'])
    context=response.extra['context_budget'];n=context['continuation_prefix_tokens']
    cost=len(response.completion_token_ids)-n
    a,b=actor(),actor();barrier=head_module.HeadBarrier(a,b,0)
    before=dict(used=a.returned_budget.used,limit=a.returned_budget.limit)
    assert before=={'used':13068,'limit':131072}
    assert barrier.head_cap==8192
    for branch in (a,b):
        assert branch.returned_budget.allowance(99999)==8192
        branch.returned_budget.charge(cost)
    # Exercise the actual hook dispatch; response/state are not reparsed or regenerated.
    hook=head_module.PairedHeadBarrierCollector._select_action_response
    first=asyncio.create_task(hook(a,None,None,None,response,None))
    await asyncio.sleep(0)
    assert not first.done()
    second=asyncio.create_task(hook(b,None,None,None,response,None))
    x,y=await asyncio.gather(first,second)
    assert x is response and y is response
    expected=131072-13068-2*cost
    assert a.collection['common_remaining_tokens']==expected
    assert all(q.returned_budget.limit-q.returned_budget.used==expected for q in (a,b))
    assert a.collection['deployment_returned_token_ceiling']==131072
    assert head_module.response_record(native_response(head_module.response_record(response)))==head_module.response_record(response)
    # An incomplete peer signals missing and wakes the completed head. No label
    # or zero reward is fabricated; complete response is not redrawn.
    c,d=actor(),actor();missing=head_module.HeadBarrier(c,d,0)
    c.returned_budget.charge(cost)
    task=asyncio.create_task(hook(c,None,None,None,response,None));await asyncio.sleep(0)
    missing.fail(1,TotalDecodeExhausted('fixed_complete_head_decode_limit'))
    try:await task
    except TotalDecodeExhausted:pass
    else:raise AssertionError('Missing peer did not release waiter with an explicit missing-pair stop')
    assert c.collection['head_barrier_status']=='missing' and c.collection['fit_allowed'] is False
    # Exhausting head cap retains already charged original usage and cannot buy
    # another chunk. This does not overwrite original limit or partial state.
    e,f=actor(),actor();exhausted=head_module.HeadBarrier(e,f,0)
    e.returned_budget.charge(8192)
    try:e.returned_budget.allowance(1)
    except TotalDecodeExhausted:pass
    else:raise AssertionError('Fixed head cap did not stop additional generation')
    assert e.returned_budget.used==13068+8192 and e.returned_budget.limit==131072
    # Unequal actual recorded response charges must still leave equal tails;
    # copied used counters would pass the equal-cost case but fail this one.
    other=native_response(history[5]['response'])
    other_cost=len(other.completion_token_ids)-other.extra['context_budget']['continuation_prefix_tokens']
    g,h=actor(),actor();unequal=head_module.HeadBarrier(g,h,0)
    g.returned_budget.charge(cost);h.returned_budget.charge(other_cost)
    gx,hy=await asyncio.gather(hook(g,None,None,None,response,None),hook(h,None,None,None,other,None))
    unequal_b=131072-13068-cost-other_cost
    assert gx is response and hy is other
    assert g.returned_budget.used!=h.returned_budget.used
    assert g.returned_budget.limit-g.returned_budget.used==h.returned_budget.limit-h.returned_budget.used==unequal_b
    report=dict(passed=True,model_calls=0,VM_calls=0,native_response_source=str(DIRECTORY/'secondary/public-history.json'),
        native_response_roundtrip=True,hook_returns_same_response_object=True,fixed_independent_head_caps=True,
        original_used_limit_preserved_during_heads=before,actual_saved_native_first_head_cost=cost,
        common_tail_tokens=expected,missing_peer_wakes_waiter=True,head_exhaustion_preserves_charged_cost=True,
        unequal_recorded_response_costs=[cost,other_cost],unequal_cost_common_tail_tokens=unequal_b,
        native_partial_or_tool_law_modified=False,native_VM_resource_canary_passed=False,
        scope='Offline synchronization/accounting with actual persisted LLMResponse; no native model/environment run',
        remaining_checks='Actual external import/fork resource canary, then bounded live native-head pilot under updated target protocol')
    output=ROOT/'artifacts/paired_head_barrier_offline_probe_20261011.json';output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))

if __name__=='__main__':asyncio.run(main())
