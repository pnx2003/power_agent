"""Read actual retained fair-trial stages, usage and official labels; no RPC."""
import importlib.util
import json
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
from scripts.shared_endpoint_actor_reservations import process_live

ROOT=Path('/cpfs01/pnx/power_agent')


def read(path):
    path=Path(path)
    if not path.exists():return None
    try:return json.loads(path.read_text())
    except json.JSONDecodeError:return None


def trial(row):
    directory=Path(row['trial']);outcome=read(directory/'single-tail-outcome.json')or{}
    events=[];eventpath=directory/'single-tail-rpc-usage.jsonl'
    if eventpath.exists():
        for line in eventpath.read_text().splitlines():
            try:events.append(json.loads(line))
            except json.JSONDecodeError:pass
    responses=[e for e in events if e.get('event')=='response_received']
    requests=sum(e.get('event')=='request_started'for e in events)
    valid=sum(e.get('valid_reported_input_output_cache_usage')is True for e in responses)
    known={name:sum((r.get('raw_usage')or{}).get(key,0)for r in responses
        if isinstance((r.get('raw_usage')or{}).get(key),int))for name,key in
        [('input_tokens','prompt_tokens'),('output_tokens','completion_tokens'),('cache_tokens','cached_tokens')]}
    selection=read(directory/'single-tail-selection.json')or{}
    if outcome.get('finished_at'):stage='finalized'
    elif(directory/'verifier/reward.txt').exists():stage='official_reward_written_waiting_native_finalization'
    elif(directory/'verifier/test-stdout.txt').exists():stage='official_verification'
    elif selection.get('sampling_finished_at'):stage='sampling_complete_waiting_publication_or_verification'
    elif events:stage='actor_RPC_started'
    elif directory.exists():stage='native_preparation'
    elif row.get('reservation'):stage='admitted_driver_startup'
    else:stage='waiting_shared_capacity'
    return dict(name=row['name'],arm=row['arm'],task=row.get('task'),pid=row['pid'],process_live=process_live(row['pid']),
        manifest_phase=row['phase'],actual_stage=stage,native_preparation=read(directory/'native_preparation_progress.json'),
        sampling_finished_at=selection.get('sampling_finished_at'),started_requests=requests,retained_responses=len(responses),
        valid_usage_responses=valid,missing_usage_responses=len(responses)-valid,
        requests_without_retained_response=requests-len(responses),known_reported_subtotals_lower_bounds=known,
        native_meta_usage_responses=sum(r.get('usage_source')=='sglang.meta_info'for r in responses),
        final_reported_usage=outcome.get('actual_rpc_usage'),finished_at=outcome.get('finished_at'),
        raw_reward=outcome.get('raw_reward'),effective_official_reward=outcome.get('effective_official_reward'),
        official_execution=outcome.get('official_execution'),cleanup_complete=outcome.get('cleanup_complete'),
        original_exception=outcome.get('original_exception'),outcome_classification=outcome.get('outcome_classification'),
        paid_actor_record=outcome.get('paid_actor_record'),frozen_encoder_billing=outcome.get('frozen_encoder_billing'),
        scorer_service_error=outcome.get('scorer_service_infrastructure_error'),outcome=str(directory/'single-tail-outcome.json'),
        model_VM_USD_unknown=True)


def main():
    models={};registry=read(ROOT/'artifacts/shared_endpoint_actor_reservations_20261011.json')
    for role,scheduler,queuepath in [('Q35','single_tail_fair_budget_fixed24_scheduler_source_round26_20261012',
        'single_tail_fair_budget_fixed24_queue_round26_20261012.json'),
        ('Q36','single_tail_q36_scheduler_source_round26_20261012','single_tail_q36_fixed24_queue_round26_20261012.json')]:
        helper=ROOT/'artifacts'/scheduler/'scripts/single_tail_fair_budget_queue_support.py'
        spec=importlib.util.spec_from_file_location('readback_'+role,helper);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        actual_queue_path=ROOT/'artifacts'/queuepath
        queue=read(actual_queue_path);rows=[trial(r)for r in queue['rows']if r.get('pid')]if queue else[]
        continuation_path=ROOT/'artifacts'/f'single_tail_{role.lower()}_fixed24_once_continuation_round26_20261012.json'
        continuation=read(continuation_path)
        if continuation:
            old_started={r['name']for r in continuation['original_started_attempts_never_replayed']}
            merged=[r for r in queue['rows']if r['name']in old_started]+continuation['rows']
            queue=dict(continuation,rows=merged)
            actual_queue_path=continuation_path
            rows=[trial(r)for r in merged if r.get('pid')]
        transport_path=ROOT/'artifacts/single_tail_Q35_transport_once_queue_round27_20261012.json'
        transport=read(transport_path) if role=='Q35' else None
        if transport:
            retained_names={r['name']for r in transport['original_started_attempts_never_replayed']}
            merged=[r for r in queue['rows']if r['name']in retained_names]+transport['rows']
            assert len(merged)==24 and len({r['name']for r in merged})==24
            assert {r['name']for r in merged}==set(transport['fixed24_names'])
            queue=dict(transport,rows=merged)
            actual_queue_path=transport_path
            rows=[trial(r)for r in merged if r.get('pid')]
        effective=[r for r in rows if r['finished_at']and r['effective_official_reward']is not None]
        finalized=[r for r in rows if r['finished_at']]
        per_arm={}
        for arm in ('full_guide','argmax','mh_other_kappa1'):
            members=[r for r in (queue or{}).get('rows',[])if r['arm']==arm]
            actual=[r for r in rows if r['arm']==arm]
            done=[r for r in actual if r['finished_at']]
            valid=[r for r in done if r['effective_official_reward']is not None]
            per_arm[arm]=dict(fixed_tasks=len(members),admitted=len(actual),finalized=len(done),
                valid_official_tasks=len(valid),unknown_official_tasks=len(done)-len(valid),
                full_passes=sum(r['effective_official_reward']==1 for r in valid),
                valid_reward_sum=sum(r['effective_official_reward']for r in valid),
                valid_reward_mean=sum(r['effective_official_reward']for r in valid)/len(valid)if valid else None,
                operational_finalized_nonpasses=sum(r['effective_official_reward']!=1 for r in done),
                pending_fixed_tasks=len(members)-len(done),
                task_results=[dict(task=r['task'],stage=r['actual_stage'],reward=r['effective_official_reward'],
                    finished_at=r['finished_at'])for r in actual])
        pilots=module.pilot_readback()
        models[role]=dict(pilots=pilots,actual_pilot_gate=module.pilot_gate(),
            queue=dict(path=str(actual_queue_path),pid=(queue or{}).get('pid'),
                process_live=process_live((queue or{}).get('pid')),phase=(queue or{}).get('phase'),
                updated_at=(queue or{}).get('updated_at'),phase_counts=dict(Counter(r['phase']for r in(queue or{}).get('rows',[]))),
                admission_blocker=(queue or{}).get('admission_blocker'),launched_rows=rows),
            per_arm_fixed_cohort=per_arm,
            effective_heldout_results=len(effective),full_passes=sum(r['effective_official_reward']==1 for r in effective),
            graded_reward_sum=sum(r['effective_official_reward']for r in effective),finalized_heldout_attempts=len(finalized),
            valid_official_reward_mean=sum(r['effective_official_reward']for r in effective)/len(effective)if effective else None,
            unknown_official_rewards=len(finalized)-len(effective),
            operational_full_passes=sum(r['effective_official_reward']==1 for r in finalized),
            operational_finalized_nonpasses=sum(r['effective_official_reward']!=1 for r in finalized),
            original_verifier_deadline_unknowns=sum((r['original_exception']or{}).get('exception_type')=='VerifierTimeoutError'for r in finalized),
            fixed_membership_trials=24,pending_original_trials=24-len(finalized),
            metric_boundary='Original-deadline full-pass vs finalized nonpass; raw/effective unknown stays unknown, not completed model-test0. Pending stays pending.',
            finalized_known_reported_token_subtotals={key:sum(r['known_reported_subtotals_lower_bounds'][key]for r in finalized)
                for key in('input_tokens','output_tokens','cache_tokens')},
            all_admitted_heldout_reported_token_lowerbounds={key:sum(r['known_reported_subtotals_lower_bounds'][key]for r in rows)
                for key in('input_tokens','output_tokens','cache_tokens')},
            pilot_and_heldout_reported_token_lowerbounds={key:sum(r['known_reported_subtotals_lower_bounds'][key]for r in rows)+
                sum(r['known_reported_rpc_subtotals'][key]for r in pilots['rows'])
                for key in('input_tokens','output_tokens','cache_tokens')},
            heldout_missing_usage_responses=sum(r['missing_usage_responses']for r in rows),
            heldout_unfinished_requests=sum(r['requests_without_retained_response']for r in rows),
            all_finalized_reported_usage_complete=all((r['final_reported_usage']or{}).get('complete_reported_usage')is True for r in finalized))
    claims=[{k:r[k]for k in('endpoint','owner_pid','slots','job','kind')}for r in registry['reservations']if process_live(r['owner_pid'])]
    result=dict(at=datetime.now(timezone.utc).isoformat(),models=models,combined_live_reservations=claims,
        combined_reserved_slots_by_endpoint={e:sum(r['slots']for r in claims if r['endpoint']==e)for e in sorted({r['endpoint']for r in claims})},
        model_API_VM_calls_from_observer=0,original_actor_or_config_changes=0,
        scope='Actual admitted preparation, sampling RPC, verifier and native cleanup separated; token subtotals retained and USD unknown; no quality-based retries')
    path=ROOT/'artifacts/single_tail_q35_q36_actual_supervision_round26_20261012.json';path.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(artifact=str(path),at=result['at'],slots=result['combined_reserved_slots_by_endpoint'],
        models={role:dict(queue=v['queue']['phase'],queue_live=v['queue']['process_live'],pilot_gate=v['actual_pilot_gate']['phase'],
            effective_results=v['effective_heldout_results'],full_passes=v['full_passes'],
            rows=[dict(name=r['name'],pid=r['pid'],live=r['process_live'],stage=r['actual_stage'],RPC=(r['started_requests'],r['retained_responses']),
                effective_reward=r['effective_official_reward'])for r in v['queue']['launched_rows']])for role,v in models.items()}),indent=2))


if __name__=='__main__':main()
