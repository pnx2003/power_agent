"""Actual pilot transport and paid-controller evidence for heldout admission."""
import json
from pathlib import Path
from datetime import datetime,timezone
from scripts.shared_endpoint_actor_reservations import process_live

ROOT=Path('/cpfs01/pnx/power_agent')
RECEIPT=ROOT/'artifacts/single_tail_fair_budget_two_pilot_launch_round26_20261012.json'
SOURCE=ROOT/'artifacts/single_tail_fair_budget_source_round26_20261012'


def read_json(path):
    path=Path(path)
    if not path.exists():return None
    try:return json.loads(path.read_text())
    except json.JSONDecodeError:return None  # An actually live writer may be publishing.


def pilot_readback():
    receipt=read_json(RECEIPT);manifest=read_json(SOURCE/'driver-manifest.json')
    registry=read_json(ROOT/'artifacts/shared_endpoint_actor_reservations_20261011.json')
    rows=[]
    for original in receipt['rows']:
        name=original['argv'][-2];item=next(r for r in manifest['trials']if r['name']==name)
        cfg=read_json(item['configuration']);directory=Path(cfg['trials_dir'])/name
        outcome=read_json(directory/'single-tail-outcome.json');progress=read_json(directory/'native_preparation_progress.json')
        events_path=directory/'single-tail-rpc-usage.jsonl';events=[]
        if events_path.exists():
            for line in events_path.read_text().splitlines():
                try:events.append(json.loads(line))
                except json.JSONDecodeError:pass
        requests=sum(e.get('event')=='request_started'for e in events)
        responses=[e for e in events if e.get('event')=='response_received']
        known=dict(input_tokens=0,output_tokens=0,cache_tokens=0)
        for response in responses:
            usage=response.get('raw_usage')or{}
            for target,key in [('input_tokens','prompt_tokens'),('output_tokens','completion_tokens')]:
                value=usage.get(key)
                if isinstance(value,int)and not isinstance(value,bool):known[target]+=value
            cached=usage.get('cached_tokens')if response.get('usage_source')=='sglang.meta_info'else(usage.get('prompt_tokens_details')or{}).get('cached_tokens')
            if isinstance(cached,int)and not isinstance(cached,bool):known['cache_tokens']+=cached
        claims=[{k:r[k]for k in ('job','owner_pid','slots','endpoint','kind')}
                for r in registry['reservations']if r['job']==name and process_live(r['owner_pid'])]
        if outcome and outcome.get('finished_at'):stage='finalized'
        elif events:stage='actor_RPC_started'
        elif directory.exists():stage='native_preparation'
        else:stage='waiting_shared_capacity'
        rows.append(dict(arm=original['arm'],name=name,pid=original['pid'],process_live=process_live(original['pid']),
            phase=stage,configuration=item['configuration'],trial=str(directory),claims=claims,
            native_preparation=progress,rpc_events=str(events_path),started_requests=requests,
            retained_responses=len(responses),valid_usage_responses=sum(e.get('valid_reported_input_output_cache_usage')is True for e in responses),
            native_meta_usage_responses=sum(e.get('usage_source')=='sglang.meta_info'for e in responses),
            known_reported_rpc_subtotals=known,
            live_subtotals_are_final_total=False,
            outcome=str(directory/'single-tail-outcome.json'),finished_at=(outcome or {}).get('finished_at'),
            cleanup_complete=(outcome or {}).get('cleanup_complete'),
            raw_reward=(outcome or {}).get('raw_reward'),effective_official_reward=(outcome or {}).get('effective_official_reward'),
            scorer_service_error=(outcome or {}).get('scorer_service_infrastructure_error'),
            actual_rpc_usage=(outcome or {}).get('actual_rpc_usage'),VM_USD_unknown=True))
    return dict(at=datetime.now(timezone.utc).isoformat(),receipt=str(RECEIPT),rows=rows,
        same_endpoint_total_live_reserved_slots=sum(r['slots']for r in registry['reservations']
            if r['endpoint']=='109.22.128.161:18600'and process_live(r['owner_pid'])),
        combined_endpoint_cap=4,heldout_actor_calls_from_this_observation=0)


def pilot_gate():
    observed=pilot_readback();checks=[]
    for row in observed['rows']:
        outcome=read_json(row['outcome']) or {}
        record=outcome.get('paid_actor_record')or{}
        usage=outcome.get('actual_rpc_usage')or{}
        metadata=(outcome.get('actor_context')or{}).get('metadata')or{}
        native=metadata.get('v82_practical_experience_mh')or{}
        ledger=record.get('paid_ledger')or{}
        deadline=record.get('absolute_sampling_deadline');start=record.get('protocol_entry_monotonic')
        declared_clock=isinstance(deadline,(int,float))and isinstance(start,(int,float))and abs(deadline-start-510)<1e-6
        if row['arm']=='full_guide':
            paid_valid=record.get('head_selection_enabled')is False and record.get('guide_full_token_limit')==8192
        else:
            heads=ledger.get('heads',[])
            paid_valid=(ledger.get('limit')==8192 and len(heads)==2 and all(isinstance(x,int)and 0<=x<=4096 for x in heads)
                and ledger.get('prefix')==0 and ledger.get('scorer')==0
                and ledger.get('paid_total')==sum(heads)+ledger.get('selected_tail',-1)
                and 0<=ledger.get('paid_total',-1)<=8192)
        check=dict(arm=row['arm'],finalized=row['finished_at']is not None,
            native_cleanup=outcome.get('cleanup_complete')is True,
            no_scorer_service_or_transport_error=not outcome.get('scorer_service_infrastructure_error'),
            actual_reported_native_RPC=usage.get('requests',0)>0 and row['native_meta_usage_responses']>0,
            complete_paid_RPC_usage=usage.get('complete_reported_usage')is True,
            actual_paid_L8192_contract=paid_valid and native.get('mode')=='guide'and native.get('total_token_limit')==8192
                and 0<=native.get('returned_tokens',-1)<=8192 and native.get('configured_mcmc_steps')==0,
            actual_absolute510_clock=declared_clock,
            actual_original_official_execution=(outcome.get('official_execution')or{}).get('valid')is True,
            quality_reward_threshold_used=False)
        check['ready']=all(value for key,value in check.items()if key not in ('arm','quality_reward_threshold_used'))
        check['failed_checks']=[key for key,value in check.items()if value is False and key not in ('quality_reward_threshold_used','ready')]
        checks.append(check)
    ready=all(c['ready']for c in checks)
    terminal_failure=any(not c['ready']and (r['phase']=='finalized'or not r['process_live'])for c,r in zip(checks,observed['rows']))
    return dict(at=observed['at'],ready=ready,phase='passed'if ready else 'terminal_gate_failure_requires_root_fix'if terminal_failure else 'waiting_actual_pilot_finalization',
        checks=checks,observed=observed,no_pilot_reward_threshold=True,automatic_retry=False,
        boundary='Actual cleanup/controller/complete reported billing and evaluator execution; pilot rewards do not select admission or order')
