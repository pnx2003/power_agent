"""Read owned first-pilot process/capacity/stage evidence, no RPC or mutation."""
import json,time
from datetime import datetime,timezone
from pathlib import Path
from scripts.shared_endpoint_actor_reservations import snapshot,process_live
ROOT=Path('/cpfs01/pnx/power_agent')
LAUNCH=ROOT/'artifacts/paired_midpoint_first_c19_endpoint_refill1_launch_round25_20261012.json'
OUTPUT=ROOT/'artifacts/paired_midpoint_first_c19_endpoint_refill1_actual_readback_round25_20261012.json'
def main():
    launch=json.loads(LAUNCH.read_text());registry=snapshot();rows=[]
    for role in launch['roles']:
        pid=role['pid'];proc=Path('/proc')/str(pid)
        try:
            command=(proc/'cmdline').read_bytes().split(b'\0');args=[s.decode(errors='replace')for s in command if s]
            environment=(proc/'environ').read_bytes().split(b'\0');envkeys={v.split(b'=',1)[0].decode(errors='replace')for v in environment}
            unset=all(k not in envkeys for k in launch['six_proxy_variables_unset'])
        except (FileNotFoundError,ProcessLookupError):args=[];unset=None
        claims=[r for r in registry['reservations'] if r['owner_pid']==pid]
        directory=Path(role['trial_namespace'])/role['trial_name'];path=directory/'collection.json'
        c=json.loads(path.read_text())if path.exists()else{}
        log=Path(role['log']);text=log.read_text(errors='replace')if log.exists()else''
        trial_log=directory/'trial.log';native_log=trial_log.read_text(errors='replace')if trial_log.exists()else''
        completed=c.get('status','').startswith('completed_')
        if completed:stage='terminal_official_readback_available'
        elif c.get('midpoint_status')=='committed':stage='midpoint_committed_native_tails'
        elif c.get('head_records'):stage='native_model_heads_returned'
        elif c.get('status') in ('paired_running','pair_missing'):stage='native_initial_fork_done_or_failed'
        elif claims:stage='capacity_acquired_native_trial_setup_or_first_model_call'
        elif process_live(pid):stage='waiting_for_shared_capacity'
        else:stage='owned_driver_ended_without_collection'
        row=dict(role=role['role'],pid=pid,process_live=process_live(pid),argv_matches_launch=args==role['argv'],
            six_proxy_variables_unset=unset,api_base=role['api_base'],actual_claims=claims,
            actual_reserved_slots=sum(r['slots']for r in claims),stage=stage,
            log=str(log),trial=str(directory),trial_config_exists=(directory/'config.json').exists(),
            pipeline_start_logged='MIDPOINT_PIPELINE_START' in text,
            native_session_created_logged='[agentbay] session=' in native_log,
            session_deleted_logged='[agentbay] session deleted' in native_log,
            collection_status=c.get('status'),head_status=c.get('head_barrier_status'),midpoint_status=c.get('midpoint_status'),
            initial_used=c.get('prefix_used_tokens'),head_costs={k:v.get('cost')for k,v in c.get('head_records',{}).items()},
            b0=c.get('midpoint_initial_common_b'),M=c.get('midpoint_bridge_cap_per_branch'),
            midpoint_arrivals=c.get('midpoint_arrivals'),bMid=c.get('midpoint_common_remaining_tokens'),
            midpoint_missing_reason=c.get('midpoint_missing_reason'),midpoint_resume_error=c.get('midpoint_resume_error'),
            aggregate_returned_tokens=c.get('aggregate_returned_tokens'),primary_all_rpc_usage=c.get('primary_all_rpc_usage'),secondary_suffix_usage=c.get('secondary_suffix_usage'),
            final_validity=c.get('midpoint_pair_validity'),supervised_labels=c.get('midpoint_supervised_labels'),
            trace_type_errors=[line.strip()for line in text.splitlines()if line.startswith(('RuntimeError:','ValueError:','TypeError:','ModuleNotFoundError:'))])
        rows.append(row)
    totals={}
    for r in registry['reservations']:totals[r['endpoint']]=totals.get(r['endpoint'],0)+r['slots']
    result=dict(at=datetime.now(timezone.utc).isoformat(),launch=str(LAUNCH),roles=rows,actual_shared_reservations_by_endpoint=totals,
        all_endpoint_reserved_slots_le4=all(n<=4 for n in totals.values()),
        actor_RPC_count_not_inferred_from_PID_or_reservation=True,model_poll_or_hidden_online_fit_performed=False)
    OUTPUT.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(output=str(OUTPUT),roles=[{k:r[k]for k in ('role','pid','process_live','actual_reserved_slots','stage','collection_status','midpoint_status')}for r in rows],capacity_ok=result['all_endpoint_reserved_slots_le4'])))
if __name__=='__main__':main()
