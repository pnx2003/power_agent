"""Actual process, collection-stage and shared-reservation readback; no RPCs."""
import json
from collections import defaultdict
from datetime import datetime,timezone
from pathlib import Path
from scripts.shared_endpoint_actor_reservations import snapshot,process_live
from scripts.paired_ready_capacity_waiters import ready_waiters
ROOT=Path(__file__).resolve().parents[1]

def main():
    registry=snapshot();rows=[]
    for item in registry['reservations']:
        row={k:item.get(k)for k in ['token','endpoint','slots','job','kind','owner_pid']};pid=item['owner_pid']
        row['owner_live']=process_live(pid)
        try:row['owner_command']=Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0',b' ').decode()
        except OSError:row['owner_command']=None
        if item['kind']=='paired-guide-collection':
            paths=[ROOT/'artifacts'/name/item['job']/'collection.json'for name in ['paired_external_collection_20261011','paired_external_collection_L8192_20261012']]
            path=next((p for p in paths if p.exists()),None)
            if path:
                data=json.loads(path.read_text());row.update(collection=str(path),pair_status=data.get('status'),
                    head_barrier_status=data.get('head_barrier_status'),original_token_limit=data.get('original_token_limit'),
                    head_cap=data.get('head_cap'),common_remaining_tokens=data.get('common_remaining_tokens'),
                    both_actor_done=data.get('both_actors_done'),secondary_actor_done=data.get('secondary_actor_done'),
                    primary_sampler_stop_recorded=data.get('primary_sampler_stop_monotonic')is not None)
            else:row['pair_status']='No checkpoint metadata yet; setup/waiting versus actual model RPC not inferred'
        rows.append(row)
    totals=defaultdict(int)
    for r in rows:totals[r['endpoint']]+=r['slots']
    queues=[]
    for name in ['paired_initial_external_remaining_training_queue_20261011.json','paired_L8192_training_queue_20261012.json']:
        path=ROOT/'artifacts'/name;data=json.loads(path.read_text());queues.append(dict(path=str(path),pid=data['pid'],owner_live=process_live(data['pid']),phase=data['phase'],
            groups=[{k:r.get(k)for k in ['task','tag','phase','pid','group_phase']}for r in data['groups']]))
    report=dict(at=datetime.now(timezone.utc).isoformat(),reservations=rows,endpoint_reserved_slots=dict(totals),cap4_all_endpoints=all(n<=4 for n in totals.values()),
        native_ready_unclaimed_pairs=ready_waiters(registry),queues=queues,
        instantaneous_model_RPC_count='Unknown; not equated with reservations, prepared VMs, drivers or paired_running status',
        actor_restart_performed=False,new_model_calls=0,new_VM_calls=0)
    path=ROOT/'artifacts/paired_native_capacity_readback_20261012.json';path.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(report=str(path),capacity=dict(totals),cap4=report['cap4_all_endpoints'],ready_waiters=len(report['native_ready_unclaimed_pairs']))))

if __name__=='__main__':main()
