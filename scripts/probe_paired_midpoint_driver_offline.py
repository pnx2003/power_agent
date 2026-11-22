"""Native archived responses and official outputs, declared stub resource fixture."""
import asyncio,copy,json,time
from pathlib import Path
from types import SimpleNamespace
from scripts.paired_midpoint_collection_support import ROOT,PROTOCOL,load_collection,midpoint_pair_validity
from scripts.probe_paired_head_barrier_offline import actor,native_response
from scripts.probe_pre_tool_value_telemetry_offline import turn
SOURCE=ROOT/'artifacts/paired_external_collection_L8192_20261012/tmax-L8192-c19dda5b-initial-head-q35-training-pilot-20261011'
OUTPUT=ROOT/'artifacts/paired_midpoint_driver_offline_round25_20261012'

class StubEnvironment:
    def __init__(self):self.paused=set()
    async def _pause_branch_parent(self,container):self.paused.add(container)
    async def _unpause_branch_parent(self,container):self.paused.discard(container)

async def main():
    p=json.loads(PROTOCOL.read_text());collector=load_collection(p)
    from paired_guide_collection import controller_resources
    from paired_head_barrier_collection import HeadBarrier
    saved=json.loads((SOURCE/'collection.json').read_text())
    canary=json.loads(Path(saved['resource_canary']).read_text())
    history=[turn(r) for r in json.loads((SOURCE/'secondary/public-history.json').read_text())]
    k=next(i for i in range(len(history)) if sum(any(c.keystrokes.strip() for c in t.commands) for t in history[:i])==4)
    state=SimpleNamespace(turns=history[:k],partial=SimpleNamespace(token_ids=[1]))
    actors=[actor(0,8192),actor(0,8192)];deadline=time.monotonic()+60
    env=StubEnvironment();branches=SimpleNamespace(branch_containers=['stub-A','stub-B'])
    for i,a in enumerate(actors):
        a._sampling_deadline=deadline;a._branches=branches;a._environment=env
        a.logs_dir=OUTPUT/str(i)/'agent';a.logs_dir.mkdir(parents=True,exist_ok=True)
        for field,value in saved['primary_prefix_controller_resources']['limits'].items():setattr(a,field,value)
        a._retained=SimpleNamespace(turns=[])
    actors[0].collection=copy.deepcopy(saved)
    actors[0].collection['original_deadline']=deadline
    heads=[native_response(saved['head_records'][str(i)]['response']) for i in (0,1)]
    head=HeadBarrier(*actors)
    for i,a in enumerate(actors):a.returned_budget.charge(saved['head_records'][str(i)]['cost'])
    values=await asyncio.gather(*(head.arrive(i,heads[i]) for i in (0,1)))
    assert all(v is heads[i] for i,v in enumerate(values))
    mid=collector.ChargeAuditedMidpointBarrier(*actors);mid.initialize()
    raw=[];bridge_costs=[400,700]
    for i,a in enumerate(actors):
        response=native_response(json.loads((SOURCE/'secondary/public-history.json').read_text())[k]['response'])
        response.usage.completion_tokens=bridge_costs[i]
        # Explicit synthetic native chunk length for this accounting fixture.
        response.completion_token_ids=list(range(bridge_costs[i]));response.extra['context_budget']['continuation_prefix_tokens']=0
        raw.append(response);a.returned_budget.charge(bridge_costs[i])
        a._retained=SimpleNamespace(turns=state.turns)
        a._collection_current=(None,None,'PUBLIC ROOT FIXTURE',2026101991,[heads[i],response])
    chat=SimpleNamespace(messages=[dict(role='user',content='Public archived fixture')])
    returned=await asyncio.gather(*(mid.arrive(i,state,chat,'Public pre-tool prompt',raw[i],False) for i in (0,1)))
    assert all(v is raw[i] for i,v in enumerate(returned)) and not env.paused
    c=actors[0].collection
    now=time.monotonic();c.update(both_actors_done=True,primary_sampler_stop_monotonic=now,
        secondary_actor_stop_monotonic=now,verifier_start_after_both_actor_stop=True,first_verifier_start_monotonic=now+1)
    gate=midpoint_pair_validity(c,SOURCE,canary)
    assert gate['valid'],gate
    assert gate['supervised_labels']==saved['head_pair_validity']['labels'] and 0 in gate['supervised_labels']
    cpath=OUTPUT/'fixture-collection.json';cpath.write_text(json.dumps(c,indent=2)+'\n')
    tests={}
    for name,mutate in (
        ('missing_charge_path',lambda x:x.pop('midpoint_native_charge_paths')),
        ('wrong_bMid',lambda x:x.update(midpoint_common_remaining_tokens=x['midpoint_common_remaining_tokens']+1)),
        ('wrong_bridge_limit',lambda x:x['midpoint_bridge_limits'].__setitem__(0,x['midpoint_bridge_limits'][0]+1)),
        ('deadline_reset',lambda x:x.update(midpoint_common_absolute_deadline=x['midpoint_common_absolute_deadline']+1)),
        ('resume_error',lambda x:x.update(midpoint_resume_error='native resume failure')),
        ('mid_missing',lambda x:x.update(midpoint_status='missing')),
        ('no_pause_certificate',lambda x:x.update(midpoint_all_owned_containers_paused_at_commit=False)),
        ('verifier_before_both_stop',lambda x:x.update(first_verifier_start_monotonic=now-1))):
        candidate=copy.deepcopy(c);mutate(candidate);bad=midpoint_pair_validity(candidate,SOURCE,canary)
        assert not bad['valid'] and bad['supervised_labels']==[None,None] and bad['raw_official_labels']==gate['raw_official_labels'],(name,bad)
        tests[name]=dict(rejected=True,failed_checks=[k for k,v in bad['checks'].items() if not v])
    report=dict(passed=True,actor_calls=0,model_calls=0,VM_calls=0,heldout_read=False,
        actual_archived_response_source=str(SOURCE),synthetic_resource_charges_explicit=True,
        common_midpoint_b=gate['recomputed']['bMid'],bridge_costs=bridge_costs,
        unchanged_raw_objects=True,partial_state_not_cleared=state.partial is not None,
        genuine_official_zero_retained=True,raw_labels=gate['raw_official_labels'],
        full_validity=gate,negative_cases=tests,fixture_collection=str(cpath),
        scope='Actual archive serialization and official-output readback plus stub accounting/control; no new native rollout or distribution certificate')
    out=ROOT/'artifacts/paired_midpoint_driver_offline_round25_20261012.json'
    out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(dict(passed=True,report=str(out),negative_cases=len(tests))))
if __name__=='__main__':asyncio.run(main())
