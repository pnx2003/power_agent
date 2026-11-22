"""Exact source/config readback without actor/VM/API calls."""
import inspect,json
from pathlib import Path
from types import SimpleNamespace
from scripts.paired_midpoint_collection_support import ROOT,TRANSPORT_REFILL_PROTOCOL as PROTOCOL,protocol_record,external_configuration,task_and_split,cache_record,resource_canary,native_control_proof,load_collection
OUTPUT=ROOT/'artifacts/paired_midpoint_endpoint_refill1_prelaunch_readback_round25_20261012.json'
PYTHON='/cpfs01/pnx/miniconda3/envs/tb2.1/bin/python'
def main():
    p=json.loads(PROTOCOL.read_text());role_rows=[]
    for prior in p['model_priors']:
        role=prior['role'];endpoint='148' if role=='Q36' else '161'
        args=SimpleNamespace(api_base=f'http://109.22.128.{endpoint}:18600/v1',name=f'tmax-piM-L8192-c19-{role.lower()}-endpointrefill1-round25-20261012',
            task_root=ROOT/'data/tmax_executable_cohort16_tasks_20261011',task=p['first_pilot_task'],
            native_image_cache=ROOT/'artifacts/tmax_native_training_image_cache_public_base_retry_20261011',
            compiled_guide=ROOT/'data/tmax_cohort16_guide_compile_20261011/compiled_experiences.json',
            resource_canary=ROOT/'artifacts/paired-external-native-initial-fork-c19-20261011/report.json',
            protocol=PROTOCOL,split='training',fit_allowed=True,model=prior['model'],tokenizer=prior['tokenizer'],seed=p['fixed_seed'],head_barrier=True,capture_batches=0,prepare_only=True)
        task,row=task_and_split(args.task_root,args.task,args.split,args.fit_allowed,PROTOCOL)
        path,cache=cache_record(task,args.native_image_cache);canary=resource_canary(task,path,args.resource_canary,0)
        native=native_control_proof(p,canary);cfg=external_configuration(args,task);kw=cfg['agent']['kwargs']
        actual=load_collection(p).ChargeAuditedMidpointCollector
        methods={name:dict(owner=next(c.__name__ for c in actual.__mro__ if name in c.__dict__),source=inspect.getsourcefile(getattr(actual,name)))for name in ['_select_action_response','_extend_exact_state','_continue_secondary','_configure_collection_pair','_promote','_extend_incumbent_exact_state','_sample_cumulative']}
        argv=[PYTHON,'-m','scripts.run_paired_midpoint_guide_collection']
        for key in ('api_base','name','task_root','task','native_image_cache','compiled_guide','resource_canary','protocol','split','model','tokenizer','seed'):argv.extend(['--'+key.replace('_','-'),str(getattr(args,key))])
        argv.extend(['--fit-allowed','--head-barrier','--capture-batches','0'])
        contract=dict(total=kw['total_token_limit'],max_reply=kw['llm_kwargs']['max_tokens'],block=kw['block_size'],sampling_seconds=kw['sampling_budget_sec'],reserve=kw['sampling_boundary_reserve_sec'],action_limit=kw['meaningful_action_limit'],repeat_limit=kw['repeated_action_limit'],capture=kw['collection_capture_batches'],source_snapshot=p['collection_source_snapshot'])
        assert contract['total']==8192 and contract['max_reply']==80000 and contract['block']==4096 and contract['sampling_seconds']==600 and contract['reserve']==90 and contract['action_limit']==128 and contract['repeat_limit']==8 and contract['capture']==0
        assert task.config.verifier.timeout_sec==120 and task.config.environment.cpus==1 and task.config.environment.memory_mb==2048
        role_rows.append(dict(role=role,configuration=cfg,actual_contract=contract,derived_H=4096,derived_bridge_M='floor(actual b0/2)',actual_mro=[c.__name__ for c in actual.__mro__],method_resolution=methods,native_control_gate=native,
            native_fork_canary=str(args.resource_canary),exact_cache=str(path),argv_after_root_review=argv,working_directory=str(ROOT),started=False,actor_calls=0))
    shared_fields_equal=role_rows[0]['actual_contract']==role_rows[1]['actual_contract']
    snapshot=Path(p['collection_source_snapshot'])
    source_equal={name:(snapshot/name).read_bytes()==(ROOT/'power_agent'/name).read_bytes() for name in p['collection_source_files']}
    report=dict(passed=shared_fields_equal and all(source_equal.values()),at_protocol_freeze=p['at'],actor_calls=0,VM_calls=0,API_calls=0,heldout_read=False,
        task_groups_planned=len(p['rows']),model_pairs_planned=2*len(p['rows']),first_reviewed_pilot=p['first_pilot_task'],
        source_snapshot_byte_equal_to_capture_source=source_equal,two_priors_not_pooled=True,roles=role_rows,
        no_midpoint_launch=True,next_step='Root implementation review before first c19 model pair launches; shared endpoint acquire2 per model, no actor retries')
    OUTPUT.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(dict(passed=report['passed'],output=str(OUTPUT),actor_calls=0)))
if __name__=='__main__':main()
