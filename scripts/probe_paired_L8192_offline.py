"""Frozen L8192 config and real-response budget hook checks; zero model/VM calls."""
import asyncio,json,time
from types import SimpleNamespace
from scripts.paired_external_collection_support import ROOT,LOW_RESOURCE_INITIAL_HEAD_PROTOCOL,INITIAL_HEAD_PROTOCOL,external_configuration,head_module
from scripts.probe_paired_head_barrier_offline import actor,native_response
from harbor.models.task.task import Task
from power_agent.diagnostic_experience_power import TotalDecodeExhausted


async def main():
    protocol=json.loads(LOW_RESOURCE_INITIAL_HEAD_PROTOCOL.read_text());rows=protocol['rows']
    assert len(rows)==8 and all(r['split']=='training' for r in rows)
    args=SimpleNamespace(protocol=LOW_RESOURCE_INITIAL_HEAD_PROTOCOL,model='openai/Qwen/Qwen3.6-35B-A3B',api_base='http://109.22.128.153:18600/v1',seed=2026101991,
        compiled_guide=ROOT/'data/tmax_cohort16_guide_compile_20261011/compiled_experiences.json',capture_batches=0,head_barrier=True,
        tokenizer='/cpfs01/pnx/models/Qwen/Qwen3.6-35B-A3B',native_image_cache=ROOT/'artifacts/tmax_native_training_image_cache_public_base_retry_20261011',name='offline-no-actor')
    configs=[]
    for row in rows:
        task=Task(row['task_path']);config=external_configuration(args,task);kwargs=config['agent']['kwargs']
        assert kwargs['total_token_limit']==8192 and kwargs['meaningful_action_limit']==128 and kwargs['sampling_budget_sec']==600 and kwargs['llm_kwargs']['max_tokens']==80000
        assert config['trials_dir']==protocol['trial_namespace']
        configs.append(dict(task=row['task'],total_token_limit=kwargs['total_token_limit'],sampling_budget_sec=kwargs['sampling_budget_sec'],meaningful_action_limit=kwargs['meaningful_action_limit'],repeated_action_limit=kwargs['repeated_action_limit'],trials_dir=config['trials_dir']))
    original=SimpleNamespace(**vars(args));original.protocol=INITIAL_HEAD_PROTOCOL
    before=external_configuration(original,Task(rows[0]['task_path']));assert before['agent']['kwargs']['total_token_limit']==131072
    directory=ROOT/'artifacts/paired_external_collection_20261011/tmax-1a03-initial-head-q36-training-pilot-20261011'
    saved=json.loads((directory/'collection.json').read_text());responses=[native_response(saved['head_records'][str(i)]['response']) for i in (0,1)]
    costs=[saved['head_records'][str(i)]['cost']for i in (0,1)]
    a,b=actor(0,8192),actor(0,8192)
    a.collection['enforced_branch_profiles']=[dict(branch_index=0,actual=dict(Memory=2147483648))]
    a._loop_counts={'public_action':1}
    barrier=head_module.HeadBarrier(a,b,0);assert barrier.head_cap==4096
    assert all(q.returned_budget.used==0 and q.returned_budget.limit==8192 and q.returned_budget.allowance(80000)==4096 for q in (a,b))
    for q,c in zip((a,b),costs):q.returned_budget.charge(c)
    hook=head_module.PairedHeadBarrierCollector._select_action_response
    returned=await asyncio.gather(hook(a,None,None,None,responses[0],None),hook(b,None,None,None,responses[1],None))
    assert returned[0]is responses[0] and returned[1]is responses[1]
    expected=8192-sum(costs);assert a.collection['common_remaining_tokens']==expected
    assert all(q.returned_budget.limit-q.returned_budget.used==expected for q in (a,b))
    snapshot=json.loads(json.dumps({k:a.collection[k] for k in ['branch_resource_states','head_barrier_enforced_branch_profiles','head_barrier_controller_resources']}))
    a.returned_budget.charge(1);a.collection['enforced_branch_profiles'].append(dict(branch_index=2));a._loop_counts['public_action']=3
    assert {k:a.collection[k] for k in snapshot}==snapshot
    assert head_module.response_record(native_response(head_module.response_record(responses[0])))==head_module.response_record(responses[0])
    c,d=actor(0,8192),actor(0,8192);missing=head_module.HeadBarrier(c,d,0);c.returned_budget.charge(4096)
    try:c.returned_budget.allowance(1)
    except TotalDecodeExhausted:pass
    else:raise AssertionError('Synthetic partial-chunk paid cap must stop generation')
    missing.fail(0,TotalDecodeExhausted('fixed_complete_head_decode_limit'));assert c.collection['head_barrier_status']=='missing'
    e,f=actor(0,8192),actor(0,8192);zero=head_module.HeadBarrier(e,f,0)
    for q in (e,f):q.returned_budget.charge(4096)
    await asyncio.gather(hook(e,None,None,None,responses[0],None),hook(f,None,None,None,responses[1],None));assert e.collection['common_remaining_tokens']==0
    report=dict(passed=True,model_calls=0,VM_calls=0,protocol=str(LOW_RESOURCE_INITIAL_HEAD_PROTOCOL),configs=configs,
        canonical_L131072_configuration_unchanged=True,initial_P=0,scorer_O=0,H=4096,actual_saved_head_costs=costs,common_b=expected,
        actual_native_response_roundtrip=True,same_raw_response_objects_returned=True,head_cap_missing_not_zero_label=True,
        barrier_resource_snapshots_unchanged_after_simulated_tail_usage_and_controller_mutation=True,
        synthetic_charged_4096_chunk_and_zero_b_boundaries=True,resource_target='Q at recorded b/deadline/controller/pi_H4096, not certification of L131072',
        physical_canary_scope='Existing exact same cache/task/boundary0 CPU/memory/import/fork reports may certify unchanged native geometry only; no model budget law from zero-model canary')
    path=ROOT/'artifacts/paired_L8192_offline_probe_20261012.json';path.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(dict(report=str(path),passed=True,H=4096,b=expected,model_calls=0,VM_calls=0)))


if __name__=='__main__':asyncio.run(main())
