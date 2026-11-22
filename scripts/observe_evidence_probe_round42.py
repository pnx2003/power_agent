"""Read current process handles and complete-task evidence, without rerunning actors."""
from datetime import datetime,timezone
import json
from pathlib import Path

ROOT=Path('/cpfs01/pnx/power_agent')


def live(pid):
    try:return Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[0]!='Z'
    except (FileNotFoundError,ProcessLookupError):return False


def main():
    queue=json.loads((ROOT/'artifacts/evidence_probe_owned_queue_round42_20261012.json').read_text())
    rows=[]
    for item in queue['rows']:
        row={k:item[k] for k in ['name','task','arm','pid']}
        row['actual_driver_live']=live(item['pid'])
        path=Path(item['outcome']);row['outcome_exists']=path.exists()
        if path.exists():
            outcome=json.loads(path.read_text())
            row.update({k:outcome.get(k) for k in ['phase','raw_reward','effective_official_reward',
                'cleanup_complete','returned_output_tokens','physical_output_matches_charge','original_exception']})
        directory=path.parent;rpc=directory/'physical-rpc-usage.jsonl';events=directory/'agent/cumulative_mcmc_events.jsonl'
        calls=[]if not rpc.exists()else[json.loads(x)for x in rpc.read_text().splitlines()]
        public=[]if not events.exists()else[json.loads(x)for x in events.read_text().splitlines()]
        row['actual_responses']=sum(x.get('event')=='response_received'for x in calls)
        row['last_event_kinds']=[x.get('event')for x in public[-3:]]
        row['probe_attempts']=[{k:x.get(k)for k in ['phase','actual_choice','probe_exit_code','auxiliary_budget_charge','turn']}
            for x in public if x.get('event')=='evidence_probe_attempt']
        rows.append(row)
    result=dict(at=datetime.now(timezone.utc).isoformat(),queue_pid=queue['pid'],queue_live=live(queue['pid']),
        declared_queue_phase=queue['phase'],fixed_cells=24,started=len(rows),pending=queue.get('pending'),
        actual_live_drivers=sum(r['actual_driver_live']for r in rows),
        finalized=sum(r.get('phase')=='native_trial_finalized'for r in rows),
        whole_task_grades=sum(r.get('effective_official_reward')is not None for r in rows),
        probe_attempts=sum(len(r['probe_attempts'])for r in rows),rows=rows,
        active_goal_completed=False,partial_grades_not_evidence_of_method_gain=True)
    (ROOT/'artifacts/evidence_probe_status_readback_round42_20261012.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))


if __name__=='__main__':main()
