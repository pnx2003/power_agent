"""Read-only native fourth-response domain coverage; no reward/verifier files accessed."""
import collections,datetime,importlib.util,json,pathlib,sys
ROOT=pathlib.Path('/cpfs01/pnx/power_agent')
PARSER=pathlib.Path('/cpfs01/pnx/miniconda3/envs/tb2.1/lib/python3.12/site-packages/harbor/agents/terminus_2/terminus_json_plain_parser.py')
def dt(x):return datetime.datetime.fromisoformat(x)
def main():
    spec=importlib.util.spec_from_file_location('native_json_parser_public_audit',PARSER);module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module);parser=module.TerminusJSONPlainParser()
    manifest=ROOT/'artifacts/single_tail_q36_source_round26_20261012/driver-manifest.json';trials=json.loads(manifest.read_text())['trials'];rows=[]
    for record in trials:
        if record['arm']!='full_guide'or record['split']!='heldout':continue
        config=json.loads(pathlib.Path(record['configuration']).read_text());directory=pathlib.Path(config['trials_dir'])/config['trial_name'];events=[json.loads(x)for x in(directory/'agent/cumulative_mcmc_events.jsonl').open()];accepted=json.loads((directory/'agent/accepted_state.json').read_text());selected=accepted['selected_sample_ids']
        samples={e['sample_id']:e for e in events if e.get('event')=='sample'};turns=[samples[i]for i in selected]
        usage=[json.loads(x)for x in(directory/'single-tail-rpc-usage.jsonl').open()];selection=json.loads((directory/'single-tail-selection.json').read_text());kw=config['agent']['kwargs']
        row={'task':record['task'],'trial_directory':str(directory),'public_source_files':['agent/accepted_state.json','agent/cumulative_mcmc_events.jsonl','agent/trajectory.json','single-tail-rpc-usage.jsonl','single-tail-selection.json'],'retained_turns':len(turns),'actual_terminal_before_fourth':any(t.get('terminal')for t in turns[:3]),'fourth_exists':len(turns)>=4,'original_config_total_output_limit':kw['total_token_limit'],'original_protocol_clock_seconds':kw['protocol_seconds'],'clock_start_monotonic_saved':selection.get('protocol_entry_monotonic'),'clock_deadline_monotonic_saved':selection.get('absolute_sampling_deadline'),'clock_absolute_UTC_at_entry_not_saved':True,'root_physical_CPU_mem_profile_saved':selection.get('matched_child_profiles')}
        if len(turns)<4:rows.append(row);continue
        third,fourth=turns[2],turns[3];sample3=dt(third['timestamp']);sample4=dt(fourth['timestamp'])
        starts=[e for e in usage if e['event']=='request_started'and sample3<dt(e['at'])<=sample4]
        received={e['request']:e for e in usage if e['event']=='response_received'}
        if not starts:row['resource_eligibility']='unknown_no_aligned_fourth_rpc';rows.append(row);continue
        starts.sort(key=lambda e:dt(e['at']));first_start=dt(starts[0]['at']);before=[e for e in usage if e['event']=='response_received'and dt(e['at'])<=first_start]
        known=all(e.get('valid_reported_input_output_cache_usage')and isinstance((e.get('raw_usage')or{}).get('completion_tokens'),int)for e in before)
        unfinished_prior=[e for e in usage if e['event']=='request_started'and dt(e['at'])<first_start and e['request']not in received]
        known=known and not unfinished_prior
        used=sum(e['raw_usage']['completion_tokens']for e in before)if known else None
        cap=min(2048,max(0,(8192-used-1024)//2),32768)if used is not None else None
        fourthlen=len(fourth.get('completion_token_ids')or[]);p=parser.parse_response(fourth['response']);meaningful=any(c.keystrokes.strip()for c in p.commands);action_valid=not p.error and(meaningful or p.is_task_complete)
        trajectory=json.loads((directory/'agent/trajectory.json').read_text());published=[s for s in trajectory['steps']if s.get('source')=='agent'];pub4=published[3]if len(published)>=4 else{}
        toolcount=len(pub4.get('tool_calls')or[])
        complete_inferred=(not p.error and toolcount>0)
        lower=next((dt(e['timestamp'])for e in events if e.get('event')=='training_experience_target_frozen'),None);upper=next((dt(e['timestamp'])for e in events if e.get('event')=='root_snapshot'),None)
        interval=[510+(lower-first_start).total_seconds(),510+(upper-first_start).total_seconds()]if lower and upper else None
        time_gate=interval[0]>75 if interval else None
        pending=bool(fourth.get('pending_completion_before'));inside=cap is not None and fourthlen<=cap
        protected=[]
        if pending:protected.append('pending_completion_before_response4')
        if row['actual_terminal_before_fourth']:protected.append('actual_terminal_prefix')
        if not action_valid:protected.append('invalid_or_nonmeaningful_fourth_action')
        if cap is not None and not inside:protected.append('primary_full_response_exceeds_frozen_preprimary_domain')
        if time_gate is False:protected.append('not_enough_remaining_time_at_preprimary')
        full_reply_rpc=[]
        for e in starts:
            response=received.get(e['request']);full_reply_rpc.append(dict(request=e['request'],started_at=e['at'],received_at=response.get('at')if response else None,reported_new_output_tokens=(response.get('raw_usage')or{}).get('completion_tokens')if response else None))
        rpcsum=sum(x['reported_new_output_tokens']for x in full_reply_rpc)if all(isinstance(x['reported_new_output_tokens'],int)for x in full_reply_rpc)else None
        row.update(fourth_sample_id=fourth['sample_id'],fourth_full_response_tokens=fourthlen,
                   fourth_context_budget=fourth.get('context_budget'),fourth_token_chunk_RPCs=full_reply_rpc,fourth_RPC_reported_new_outputs_sum=rpcsum,fourth_RPC_sum_matches_assembled_tokenIDs=rpcsum==fourthlen,
                   primary_complete_status_field_not_archived=True,primary_complete_status_inferred_from_frozen_complete_only_command_execution=complete_inferred,
                   published_fourth_actual_tool_calls=toolcount,native_parser_error=p.error or None,native_parser_warning=p.warning or None,native_action_valid_meaningful_or_complete=action_valid,
                   pending_completion_before_fourth=pending,third_pending_completion_after=third.get('pending_completion_after'),
                   paid_returned_output_before_fourth_generation=used,retained_first3_tokens=sum(len(t.get('completion_token_ids')or[])for t in turns[:3]),
                   paid_prefix_provenance='SGLang reported NEW completion usage of all returned RPCs before first fourth-response request; does not sum assembled continuation prefixes twice',
                   unreturned_prior_requests=len(unfinished_prior),preprimary_available_output_tokens=8192-used if used is not None else None,
                   reserve1024_domain_limit_cap2048=cap,response4_within_frozen_domain=inside,
                   preprimary_UTC_request_started=starts[0]['at'],protocol_entry_UTC_bracket=[lower.isoformat(),upper.isoformat()]if lower and upper else None,
                   preprimary_seconds_left_interval_under_510s_clock=interval,remaining_clock_exact_value=None,
                   clock_provenance='Monotonic start/deadline saved but no paired entry UTC. UTC event bracket uses frozen order training_experience_target_frozen -> protocolentry -> rootsnapshot; assumes historical wallclock has no jump. Requeststart slightly later than pre-generation hook, so interval is conservative for original arming gate.',
                   time_gate_gt75_supported_by_lower_bound=time_gate,
                   optional_proposal_token_credit_before_fourth=32768,
                   protected_reasons=protected,domain_coverage='supported_eligible'if not protected and complete_inferred and time_gate else'protected'if protected else'unknown')
        rows.append(row)
    assert len(rows)==8
    count=collections.Counter(r.get('domain_coverage','unknown')for r in rows)
    report={'scope':'All eight fixed Q36 heldout fullguide publicarchives, not outcome-based task selection or method success. Existing actor trajectories differ from possible future extra-head timing.','domain':{'boundary':'state.turns3 before fourth response generation','total_output_limit':8192,'proposal_cap':2048,'tail_reserve':1024,'H':'max(0,min(2048,floor((preprimary_available-1024)/2),32768))','clock_seconds':510,'arming_remaining_seconds_strictly_gt':75,'pending_and_terminal_excluded':True},'rows':rows,'counts':dict(count),'actual_earlyterminal_before_fourth':sum(r['actual_terminal_before_fourth']for r in rows),'task_reward_verifier_labels_read':False,'unknowns_preserved':True,'source_current_late_preaction_file':'power_agent/shared_prefix_late_preaction_mh.py','native_complete_inference_source':'artifacts/single_tail_q36_source_round26_20261012/power_agent/factorial_artifact_mcmc_power.py:534/679; only complete response parsed into actual executed commands','network_API_VM_GPU_download_oldturn_execution_calls':0,'outcome_or_fit_recommended_from_coverage':False}
    out=ROOT/'artifacts/q36_fullguide8_late_preaction_domain_audit_round31_20261012.json';out.write_text(json.dumps(report,indent=2));print(json.dumps({'artifact':str(out),'counts':dict(count),'rows':[{'task':r['task'],'tokens4':r.get('fourth_full_response_tokens'),'used_before4':r.get('paid_returned_output_before_fourth_generation'),'H':r.get('reserve1024_domain_limit_cap2048'),'left_interval':r.get('preprimary_seconds_left_interval_under_510s_clock'),'domain':r.get('domain_coverage'),'protected':r.get('protected_reasons'),'RPCchunkmatch':r.get('fourth_RPC_sum_matches_assembled_tokenIDs')}for r in rows]}))
if __name__=='__main__':main()
