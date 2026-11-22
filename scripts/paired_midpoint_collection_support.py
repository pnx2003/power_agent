"""Independent pi_M setup and arithmetic/actual-evidence validity gates."""
import copy,importlib.util,json,sys
from pathlib import Path
from scripts.paired_external_collection_support import (ROOT,module,LOW_RESOURCE_INITIAL_HEAD_PROTOCOL,
    external_configuration as initial_configuration,task_and_split,cache_record,resource_canary,
    head_pair_validity,e67d_verifier_compatibility)
PROTOCOL=ROOT/'artifacts/paired_training_cohort8_midpoint_piM_L8192_protocol_20261012.json'
TRANSPORT_REFILL_PROTOCOL=ROOT/'artifacts/paired_training_cohort8_midpoint_piM_L8192_endpoint_refill1_protocol_20261012.json'
CONTINUATION_PROTOCOL=ROOT/'artifacts/paired_training_cohort8_midpoint_piM_L8192_fixed8_continuation_protocol_20261012.json'

def protocol_record(args):
    actual=Path(args.protocol).resolve()
    if actual not in (PROTOCOL.resolve(),TRANSPORT_REFILL_PROTOCOL.resolve(),CONTINUATION_PROTOCOL.resolve()):raise ValueError('Use the distinct frozen pi_M protocol')
    p=json.loads(actual.read_text())
    if actual in (TRANSPORT_REFILL_PROTOCOL.resolve(),CONTINUATION_PROTOCOL.resolve()):
        role='Q35' if 'Qwen3.5' in args.model else 'Q36'
        if args.api_base!=p['model_endpoints'][role]:raise ValueError('Actual shared-capacity endpoint must match corrected frozen role/port18600')
        correction=json.loads(Path(p['endpoint_correction']['original_cancel_cleanup']).read_text())
        if correction['phase']!='both_owned_drivers_cancelled_and_native_cleanup_complete':raise RuntimeError('Original wrong-endpoint owned cleanup must finish before any refill')
    if args.split!='training' or not args.fit_allowed or args.capture_batches!=0 or not args.head_barrier:
        raise ValueError('Midpoint pilot is fixed training-only, initial capture0 with head barrier')
    if actual==CONTINUATION_PROTOCOL.resolve():
        if args.task not in p['requested_remaining_tasks']:raise ValueError('Continuation only original remaining7, no c19 replay/heldout')
        if not getattr(args,'prepare_only',False) and p.get('actor_launch_authorized') is not True:raise ValueError('Remaining7 protocol is config-review only until root authorization')
    elif args.task!=p['first_pilot_task']:raise ValueError('Current reviewed pilot scope is the first frozen c19 task only; remaining seven rows stay planned, not launched')
    if args.seed!=p['fixed_seed']:raise ValueError('Frozen sampling seed mismatch')
    prior=next((r for r in p['model_priors'] if r['model']==args.model),None)
    if prior is None or Path(prior['tokenizer']).resolve()!=Path(args.tokenizer).resolve():raise ValueError('Frozen separate model/tokenizer prior mismatch')
    return p

def load_collection(p):
    directory=Path(p['collection_source_snapshot'])
    for name in p['collection_source_files']:
        spec=importlib.util.spec_from_file_location(name[:-3],directory/name)
        loaded=importlib.util.module_from_spec(spec);sys.modules[spec.name]=loaded;spec.loader.exec_module(loaded)
    return sys.modules['paired_midpoint_charge_collection']

def native_control_proof(p,canary):
    proof=json.loads(Path(p['required_native_control_proof']).read_text())
    checks=dict(completed=proof.get('phase')=='completed',passed=proof.get('passed') is True,
        cleanup=proof.get('cleanup_complete') is True,exact_import=proof.get('native_import_validated') is True,
        zero_model=proof.get('model_calls')==0 and proof.get('actor_calls')==0,
        no_hidden=proof.get('hidden_tests_uploaded_or_run') is False,
        both_resumed=proof.get('actual_both_resume_verified') is True)
    profiles=proof.get('actual_resource_profiles',[])
    generic=p.get('native_pause_control_proof_scope')=='generic_docker_control_capability_same_actual_CPU_memory'
    if not generic:checks['same_initial_native_image']=proof.get('task')==canary.get('task') and Path(proof['cache_record']).resolve()==Path(canary['cache_record']).resolve()
    checks['initial_native_cpu_memory_enforced']=canary.get('actual_cpu_memory_enforced') is True and all(canary.get('branch_kernel_limits_match_declared_resources',{}).get(k) is True for k in ('primary','secondary'))
    checks['actual_resources']=len(profiles)==3 and all(x==canary['original_resources'] for x in profiles)
    paused=proof.get('paused_counter_values',[]);resume=proof.get('resumed_counter_values',[])
    checks['process_retention']=len(paused)==2 and paused[0]==paused[1] and len(resume)==2 and all(len(x)==2 for x in resume) and all(resume[1][role]>resume[0][role] for role in (0,1))
    for field in ('required_offline_control_proof','required_cancellation_proof'):
        record=json.loads(Path(p[field]).read_text());checks[field]=record.get('passed') is True
    if not all(checks.values()):raise RuntimeError('Completed native pause/resume/cleanup proof failed: '+str(checks))
    return dict(path=p['required_native_control_proof'],checks=checks,generic_task_image_reuse=generic,proof_task=proof.get('task'),current_task=canary.get('task'),scope='Generic Docker control capability on same actual CPU/memory, separate own-task exact-cache initialfork canary; each real pair still requires own pause/resume gate, not a same-image or solo-continuation proof' if generic else 'Native container control capability, not model or solo-continuation distribution proof')

def external_configuration(args,task):
    p=protocol_record(args);load_collection(p)
    parent=copy.copy(args);parent.protocol=LOW_RESOURCE_INITIAL_HEAD_PROTOCOL
    config=initial_configuration(parent,task)
    config['agent']['import_path']='paired_midpoint_charge_collection:ChargeAuditedMidpointCollector'
    config['agent']['kwargs']['midpoint_barrier_enabled']=True
    config['trials_dir']=p['trial_namespace']
    return config

def _history_actions(rows):
    return sum(any(c.get('keystrokes','').strip() for c in r.get('commands',[])) for r in rows)

def midpoint_pair_validity(c,directory,canary):
    """Recompute from immutable native snapshots; never infer missing labels."""
    head=head_pair_validity(c,directory,canary)
    checks={'initial_head_gate':head['valid'],'initial_capture_zero':c.get('collection_capture_batches')==0 and c.get('prefix_used_tokens')==0,
        'midpoint_committed':c.get('midpoint_status')=='committed',
        'actual_paused_at_commit':c.get('midpoint_all_owned_containers_paused_at_commit') is True,
        'actual_resumed':c.get('midpoint_all_owned_containers_resumed') is True and not c.get('midpoint_resume_error') and not c.get('midpoint_canceled_during_restoration'),
        'no_midpoint_error':not c.get('midpoint_missing_reason') and c.get('midpoint_action_batches')==4,
        'no_scorer':c.get('scorer_returned_tokens')==0 and c.get('scorer_present') is False,
        'secondary_owned_cleanup':c.get('secondary_cleanup_complete') is True,
        'prefix_controllers_equal':c.get('prefix_controller_resources_equal') is True}
    arithmetic={};records=[];charges=[]
    try:
        L=8192;P=c['prefix_used_tokens'];heads=[c['head_records'][str(i)]['cost'] for i in (0,1)]
        b0=L-P-sum(heads);M=b0//2
        used0=c['midpoint_initial_used'];limits=c['midpoint_bridge_limits'];states=c['midpoint_branch_resource_states']
        deadline=c['midpoint_common_absolute_deadline'];commit=c['midpoint_commit_monotonic']
        resumed={str(k):v for k,v in c['midpoint_resumed_roles'].items()};arrivals={str(k):v for k,v in c['midpoint_arrivals'].items()}
        for i in (0,1):
            records.append(json.loads(Path(arrivals[str(i)]['prefix_path']).read_text()))
            charges.append(json.loads(Path(c['midpoint_native_charge_paths'][str(i)]).read_text()))
        d=[r['branch_used_tokens']-used0[i] for i,r in enumerate(records)]
        b=b0-sum(d)
        checks['initial_and_bridge_budget']=used0==[P+x for x in heads] and c['head_cap']==4096 and b0==c['common_remaining_tokens']==c['midpoint_initial_common_b'] and M==c['midpoint_bridge_cap_per_branch'] and limits==[u+M for u in used0]
        from scripts.audit_paired_guide_collection import native_prefix
        checks['actual_complete_mid_request_context']=all(native_prefix(r['current_raw_response']) is not None for r in records)
        profiles=c.get('head_barrier_enforced_branch_profiles',[])
        checks['actual_branch_profiles_at_head']=len(profiles)>=2 and all(x.get('actual')==canary['original_resources'] for x in profiles)
        checks['complete_k4_public_prefix']=all(r['boundary_action_batches']==4 and _history_actions(r['input_public_history'])==4 and r['controller_resources']['prefix_state']['meaningful_actions']==4 and r['current_raw_response']['extra']['generation_status']=='complete' and r['hidden_verifier_read'] is False and r['native_container_paused'] is True for r in records)
        checks['all_actual_rpc_charges']=all(q['rpc_charge_records'] and all(isinstance(x['completion_tokens'],int) and not isinstance(x['completion_tokens'],bool) and x['completion_tokens']>=0 and isinstance(x.get('continuation_prefix_tokens'),int) and 0<=x['continuation_prefix_tokens']<=x['completion_token_ids_count'] and x['completion_tokens']==x['completion_token_ids_count']-x['continuation_prefix_tokens'] for x in q['rpc_charge_records']) and sum(x['completion_tokens'] for x in q['rpc_charge_records'])==q['used']==records[i]['branch_used_tokens'] and q['current_raw_response']==records[i]['current_raw_response'] and q['controller_resources']==records[i]['controller_resources'] and q['limit']==limits[i] and q['branch_role']==records[i]['branch_role']==i for i,q in enumerate(charges))
        checks['bridge_and_common_tail']=all(0<=x<=M for x in d) and b>0 and b==c['midpoint_common_remaining_tokens'] and all(arrivals[str(i)]['spent']==d[i]==records[i]['bridge_returned_tokens'] and states[i]==dict(used=records[i]['branch_used_tokens'],limit=records[i]['branch_used_tokens']+b,remaining=b) for i in (0,1)) and P+sum(heads)+sum(d)+b==L==c['midpoint_selected_tail_decode_ceiling']
        expected={'_meaningful_action_limit':128,'_max_episodes':1000000,'repeated_action_limit':8,'_block_size':4096,'public_review_limit':0,'_preserve_live_on_action_error':True,'_require_restorable_turns':False,'_final_candidate_selection':False}
        checks['declared_controller_contract']=all(all(r['controller_resources']['limits'].get(k)==v for k,v in expected.items()) for r in records)
        checks['immutable_controller_contract']=all(r['controller_resources']['limits']==c['primary_prefix_controller_resources']['limits']==c['secondary_prefix_controller_resources']['limits'] for r in records)
        checks['inherited_absolute_deadline']=deadline==c['common_absolute_deadline']==c['original_deadline'] and all(r['absolute_deadline']==q['absolute_deadline']==deadline for r,q in zip(records,charges)) and commit<deadline and abs(c['midpoint_common_remaining_seconds']-(deadline-commit))<1e-6
        checks['charge_pause_commit_resume_order']=all(q['captured_monotonic']<=r['arrival_monotonic']<=commit<=resumed[str(i)]<=max(c['primary_sampler_stop_monotonic'],c['secondary_actor_stop_monotonic']) for i,(r,q) in enumerate(zip(records,charges)))
        arithmetic=dict(L=L,P=P,heads=heads,b0=b0,M=M,bridge_costs=d,bMid=b,used0=used0,commit_resource_states=states,deadline=deadline)
    except (KeyError,TypeError,ValueError,OSError,IndexError) as error:
        checks['complete_midpoint_evidence']=False;arithmetic['missing_evidence']=type(error).__name__+': '+str(error)
    valid=all(checks.values())
    return dict(valid=valid,checks=checks,recomputed=arithmetic,initial_head_validity=head,
        raw_official_labels=head['labels'],supervised_labels=head['labels'] if valid else [None,None],
        paired_outcome_T=head['paired_outcome_T'] if valid else None,
        target_scope='Auxiliary paired waiting/unpause and after-both serial official grading at common bMid under pi_M; no solo-promotion/deployment claim')
