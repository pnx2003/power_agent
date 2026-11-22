"""Archived native-response/pre-tool snapshot checks; no actor or VM launch."""
import asyncio,json,time
from pathlib import Path
from types import SimpleNamespace,MethodType
from scripts.paired_external_collection_support import ROOT,head_module,module
from scripts.probe_paired_head_barrier_offline import actor,native_response
SOURCE=ROOT/'artifacts/paired_external_collection_L8192_20261012/tmax-L8192-c19dda5b-initial-head-q35-training-pilot-20261011'
OUTPUT=ROOT/'artifacts/pre_tool_value_telemetry_offline_20261012'
def turn(row):
    fields=dict(row);fields['response']=native_response(row['response']);fields['commands']=[SimpleNamespace(**c)for c in row['commands']]
    return SimpleNamespace(**fields)
def equip(a,role):
    a.logs_dir=OUTPUT/str(role);a.logs_dir.mkdir(parents=True,exist_ok=True)
    path=a.logs_dir/'pre_tool_value_prefixes.jsonl'
    if path.exists():path.unlink()
    a._pre_tool_value_telemetry_enabled=True;a._pre_tool_value_telemetry_seen=set()
    a._record_pre_tool_value_prefix=MethodType(head_module.PairedHeadBarrierCollector._record_pre_tool_value_prefix,a)
    a._collection_current=(None,None,'Archived native public root prompt',None,None)
    return a
async def main():
    OUTPUT.mkdir(parents=True,exist_ok=True)
    saved=json.loads((SOURCE/'collection.json').read_text())
    history=[turn(r)for r in json.loads((SOURCE/'secondary/public-history.json').read_text())]
    heads=[native_response(saved['head_records'][str(i)]['response'])for i in range(2)]
    costs=[saved['head_records'][str(i)]['cost']for i in range(2)]
    a,b=[equip(actor(0,8192),i)for i in range(2)]
    for q in(a,b):q._loop_counts={'before':1}
    barrier=head_module.HeadBarrier(a,b,0)
    hook=head_module.PairedHeadBarrierCollector._select_action_response
    state=SimpleNamespace(turns=[],partial=None);chat=SimpleNamespace(messages=[{'role':'user','content':'Public offline fixture chat'}])
    for q,c in zip((a,b),costs):q.returned_budget.charge(c)
    raw=await asyncio.gather(hook(a,state,chat,history[0].input_prompt,heads[0],False),hook(b,state,chat,history[0].input_prompt,heads[1],False))
    assert raw[0]is heads[0] and raw[1]is heads[1]
    snapshots=[]
    for i,q in enumerate((a,b)):
        rows=[json.loads(line)for line in(q.logs_dir/'pre_tool_value_prefixes.jsonl').read_text().splitlines()]
        assert len(rows)==1 and rows[0]['boundary_meaningful_action_batches']==0
        assert rows[0]['returned_budget']==saved['branch_resource_states'][i]
        assert rows[0]['common_head_barrier_committed'] is True
        snapshots.append(rows[0])
    # Prefix records contain only completed preceding public turns, never the
    # observation from the just-returned native assistant response.
    observed=[]
    for count in (4,8):
        index=next(i for i in range(len(history))if module.action_counts(history[:i])[0]==count)
        prefix=history[:index];current=history[index]
        state=SimpleNamespace(turns=prefix,partial=None)
        budget_before=(a.returned_budget.used,a.returned_budget.limit)
        returned=await hook(a,state,chat,current.input_prompt,current.response,False)
        assert returned is current.response and budget_before==(a.returned_budget.used,a.returned_budget.limit)
        observed.append(dict(boundary=count,archived_history_index=index,public_prefix=module.public_history(prefix)))
        await hook(a,state,chat,current.input_prompt,current.response,False)
    path=a.logs_dir/'pre_tool_value_prefixes.jsonl';rows=[json.loads(line)for line in path.read_text().splitlines()]
    assert [r['boundary_meaningful_action_batches']for r in rows]==[0,4,8]
    for r,e in zip(rows[1:],observed):
        assert r['input_public_history']==e['public_prefix']
        assert r['local_exact_state']['native_meaningful_actions']==e['boundary']
        assert set(r).isdisjoint({'reward','final_tokens','verifier','future_observations'})
    original=path.read_bytes();chat.messages[0]['content']='Later mutated chat';a._loop_counts['before']=2;a.returned_budget.charge(1)
    assert path.read_bytes()==original
    c=equip(actor(0,8192),2);c._head_barrier=None
    await hook(c,SimpleNamespace(turns=[],partial=None),chat,'prompt',heads[0],False)
    assert not(c.logs_dir/'pre_tool_value_prefixes.jsonl').exists()
    report=dict(passed=True,actor_calls=0,model_calls=0,VM_calls=0,source=str(SOURCE),fixed_boundaries=[0,4,8],
        actual_archived_native_response_roundtrip=True,same_raw_objects_returned=True,boundary0_after_both_paid_heads_and_common_b=True,
        first_event_only_per_branch_boundary=True,no_current_or_future_tool_observation_in_prefix=True,
        paid_budget_and_controller_policy_unchanged_by_telemetry=True,serialized_snapshots_immutable_after_mutation=True,
        no_capture_without_committed_common_head_barrier=True,
        scope='Offline native archived responses with stub synchronization/resource fixtures; not a new native actor run or runtime equivalence proof',
        missing_old_telemetry_not_reconstructed=True)
    p=ROOT/'artifacts/pre_tool_value_telemetry_offline_20261012.json';p.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(dict(passed=True,report=str(p))))
if __name__=='__main__':asyncio.run(main())
