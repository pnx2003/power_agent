"""Read owned continuation stage/cost evidence without SDK/model requests."""
import json
from datetime import datetime, timezone
from pathlib import Path
from scripts.shared_endpoint_actor_reservations import snapshot, process_live

ROOT = Path('/cpfs01/pnx/power_agent')
QUEUE = ROOT / 'artifacts/paired_midpoint_fixed8_continuation_queue_round26_20261012.json'
OUTPUT = ROOT / 'artifacts/paired_midpoint_fixed8_continuation_actual_readback_round26_20261012.json'

def main():
    queue = json.loads(QUEUE.read_text())
    registry = snapshot()
    rows = []
    for item in queue['rows']:
        config = json.loads(Path(item['configuration']).read_text())
        directory = Path(config['trials_dir']) / config['trial_name']
        collection_file = directory / 'collection.json'
        collection = json.loads(collection_file.read_text()) if collection_file.exists() else {}
        pid = item.get('pid')
        claims = [r for r in registry['reservations'] if pid and r['owner_pid'] == pid]
        live = bool(pid and process_live(pid))
        try:
            proc = Path('/proc') / str(pid)
            argv = [s.decode(errors='replace') for s in (proc / 'cmdline').read_bytes().split(b'\0') if s]
            envkeys = {s.split(b'=', 1)[0].decode(errors='replace') for s in (proc / 'environ').read_bytes().split(b'\0') if s}
            six_unset = all(k not in envkeys for k in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','all_proxy','ALL_PROXY'))
        except (FileNotFoundError, ProcessLookupError):
            argv, six_unset = [], None
        native_path = directory / 'native_preparation_progress.json'
        native = json.loads(native_path.read_text()) if native_path.exists() else None
        native_log_path = directory / 'trial.log'
        native_log = native_log_path.read_text(errors='replace') if native_log_path.exists() else ''
        status = collection.get('status', '')
        if status.startswith('completed_'):
            stage = 'terminal_official_readback_available'
        elif collection.get('midpoint_status') == 'committed':
            stage = 'midpoint_committed_native_tails'
        elif collection.get('head_records'):
            stage = 'actual_heads_returned'
        elif status in ('paired_running', 'pair_missing'):
            stage = 'native_initial_fork_done_or_failed'
        elif live and claims:
            stage = 'native_trial_setup_or_first_model_call_not_inferred'
        elif live:
            stage = 'waiting_for_shared_capacity'
        elif pid:
            stage = 'owned_driver_terminal_without_collection'
        else:
            stage = item['phase']
        row = dict(task=item['task'], group=item['group'], role=item['role'],
            endpoint=item['endpoint'], pid=pid, process_live=live, queue_phase=item['phase'], stage=stage,
            argv_matches_approved=(argv == item['argv_after_root_review']) if live else None,
            six_proxy_variables_unset=six_unset, actual_claims=claims,
            actual_reserved_slots=sum(r['slots'] for r in claims),
            trial=str(directory), native_preparation=native,
            native_session_created_logged='[agentbay] session=' in native_log,
            native_session_deleted_logged='[agentbay] session deleted' in native_log,
            collection_status=collection.get('status'), head_status=collection.get('head_barrier_status'),
            midpoint_status=collection.get('midpoint_status'),
            midpoint_missing_reason=collection.get('midpoint_missing_reason'),
            midpoint_resume_error=collection.get('midpoint_resume_error'),
            head_costs={k:v.get('cost') for k,v in collection.get('head_records',{}).items()},
            b0=collection.get('midpoint_initial_common_b'), M=collection.get('midpoint_bridge_cap_per_branch'),
            midpoint_arrivals=collection.get('midpoint_arrivals'), bMid=collection.get('midpoint_common_remaining_tokens'),
            final_validity=collection.get('midpoint_pair_validity'),
            supervised_labels=collection.get('midpoint_supervised_labels'),
            raw_labels=collection.get('midpoint_pair_validity',{}).get('raw_official_labels'),
            primary_stop_reason=collection.get('primary_stop_reason'),
            primary_sampling_error=collection.get('primary_sampling_error'),
            secondary_stop_reason=collection.get('secondary_stop_reason'),
            secondary_stop_error=collection.get('secondary_stop_error'),
            aggregate_returned_tokens=collection.get('aggregate_returned_tokens'),
            primary_all_rpc_usage=collection.get('primary_all_rpc_usage'),
            secondary_suffix_usage=collection.get('secondary_suffix_usage'))
        rows.append(row)
    totals = {}
    for claim in registry['reservations']:
        totals[claim['endpoint']] = totals.get(claim['endpoint'], 0) + claim['slots']
    valid = [r for r in rows if (r['final_validity'] or {}).get('valid') is True]
    result = dict(at=datetime.now(timezone.utc).isoformat(), source_queue=str(QUEUE),
        parent_pid=queue['pid'], parent_live=process_live(queue['pid']), parent_phase=queue['phase'],
        planned_remaining_pairs=14, original8_order=queue['original8_order'],
        role_pair_limits=queue['role_pair_limits'], rows=rows,
        actual_shared_reserved_slots_by_endpoint=totals,
        all_endpoint_reserved_slots_le4=all(v <= 4 for v in totals.values()),
        completed_valid_remaining_pairs=len(valid),
        final_known_remaining_output_tokens=sum(r['aggregate_returned_tokens'] for r in rows
            if r['collection_status'] and r['collection_status'].startswith('completed_')
            and isinstance(r['aggregate_returned_tokens'], (int,float))),
        no_actor_RPC_count_inferred_from_PID_or_reservation=True, model_calls=0, VM_calls=0,
        supervision_scope='Independent priors; common-mid-budget auxiliary after-both grading. Missing null retained, no heldout, no deployment gain claim.')
    OUTPUT.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(dict(output=str(OUTPUT), parent_pid=result['parent_pid'],
        valid_remaining=len(valid), actual_capacity=totals,
        live=[dict(role=r['role'],task=r['task'],pid=r['pid'],stage=r['stage']) for r in rows if r['process_live']])))
    return result

if __name__ == '__main__':
    main()
