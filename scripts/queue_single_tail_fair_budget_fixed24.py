"""Fixed heldout8 x three arms, once only, shared actual capacity <=4."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid
from datetime import datetime,timezone
sys.path[:0]=[str(Path(__file__).resolve().parents[1]),'/cpfs01/pnx/power_agent']
from scripts.shared_endpoint_actor_reservations import adopt,release,process_live,locked_registry,canonical_endpoint
from scripts.single_tail_fair_budget_queue_support import pilot_gate,read_json

ROOT=Path('/cpfs01/pnx/power_agent')
PREPARED=ROOT/'artifacts/single_tail_fair_budget_fixed24_queue_prepare_round26_20261012.json'
OUTPUT=ROOT/'artifacts/single_tail_fair_budget_fixed24_queue_round26_20261012.json'


def stamp():return datetime.now(timezone.utc).isoformat()


def ready_midpoint_pending():
    path=ROOT/'artifacts/paired_midpoint_fixed8_continuation_queue_round26_20261012.json'
    queue=read_json(path)
    if not queue or not process_live(queue.get('pid'))or queue.get('phase')!='running':return None
    from scripts.queue_paired_midpoint_fixed8_continuation import readiness
    for row in queue['rows']:
        if row['role']=='Q35'and row['phase']in ('queued','waiting_shared_capacity'):
            try:proof=readiness(row)
            except (OSError,ValueError,RuntimeError,KeyError):continue
            return dict(owner_pid=queue['pid'],task=row['task'],actual_native_readiness=proof,source=str(path))
    return None


def acquire_fair(row):
    # Same atomic registry/cap as every owner. A proved ready original midpoint
    # keeps2 future slots; existing actors are never stopped. Once that queue
    # finishes or has no native-ready waiter, fair trials may use all4 slots.
    priority=ready_midpoint_pending();endpoint=canonical_endpoint(row['endpoint']);slots=row['reserved_slots']
    with locked_registry()as data:
        used=sum(r['slots']for r in data['reservations']if r['endpoint']==endpoint)
        fair=sum(r['slots']for r in data['reservations']if r['endpoint']==endpoint and r['kind']=='single-tail-fair-budget')
        if used+slots>4 or priority and fair+slots>2:return None
        claim=dict(token=uuid.uuid4().hex,endpoint=endpoint,api_base=row['endpoint'],slots=slots,
            job=row['name'],kind='single-tail-fair-budget',owner_pid=os.getpid(),acquired_at=stamp(),
            native_ready_original_midpoint_priority=priority)
        data['reservations'].append(claim)
        return dict(claim)


def main(args):
    prepared=read_json(PREPARED)
    if not args.launch:
        print(json.dumps(dict(prepared=str(PREPARED),pilot_gate=pilot_gate(),actor_calls=0,VM_calls=0),indent=2));return
    if OUTPUT.exists():raise RuntimeError('Fixed24 queue already has retained history; no automatic reload or replay')
    rows=[dict(r,phase='queued',pid=None)for r in prepared['rows']]
    data=dict(pid=os.getpid(),started_at=stamp(),phase='waiting_pilot_gate',prepared=str(PREPARED),rows=rows,
        fixed_membership=24,owned_fairdriver_process_limit=4,actual_shared_endpoint_slot_cap=4,
        automatic_retry=False,reward_based_order=False,holdout_fit_allowed=False)
    def persist():
        data['updated_at']=stamp();OUTPUT.write_text(json.dumps(data,indent=2)+'\n')
    persist();children={}
    while True:
        for row in rows:
            if row['phase']!='driver_live'or process_live(row['pid']):continue
            child=children[row['pid']];row.update(phase='terminal',exit_code=child.poll(),ended_at=stamp())
            outcome=read_json(Path(row['trial'])/'single-tail-outcome.json')
            if outcome:
                row.update(raw_reward=outcome.get('raw_reward'),effective_official_reward=outcome.get('effective_official_reward'),
                    cleanup_complete=outcome.get('cleanup_complete'),actual_rpc_usage=outcome.get('actual_rpc_usage'),
                    scorer_service_error=outcome.get('scorer_service_infrastructure_error'))
            else:row['missing_outcome_reason']='Driver terminal without retained outcome; not zero'
            if not outcome or not outcome.get('cleanup_complete')or outcome.get('scorer_service_infrastructure_error')or not(outcome.get('official_execution')or{}).get('valid'):
                data.update(phase='paused_new_admission_actual_infrastructure_failure',admission_blocker=dict(name=row['name'],outcome=row.get('missing_outcome_reason')or outcome))
            release(row['reservation']['token'],reason='owned_fixed24_driver_proved_terminal_retained_cost_no_retry')
            persist()
        if data['phase']=='paused_new_admission_actual_infrastructure_failure':
            if not any(r['phase']=='driver_live'and process_live(r['pid'])for r in rows):return
            persist();time.sleep(180);continue
        gate=pilot_gate();data['pilot_gate']=gate
        if not gate['ready']:
            data['phase']=gate['phase'];persist()
            if gate['phase']=='terminal_gate_failure_requires_root_fix':return
            time.sleep(180);continue
        data['phase']='running_fixed24_after_actual_pilot_gate'
        active=sum(row['phase']=='driver_live'and process_live(row['pid'])for row in rows)
        for row in rows:
            if active>=4:break
            if row['phase']!='queued':continue
            cfg=read_json(row['configuration'])
            if Path(row['trial']).exists():
                data.update(phase='paused_new_admission_actual_infrastructure_failure',admission_blocker=dict(name=row['name'],reason='Once namespace already exists; do not replay'));persist();break
            expected=2026102601+104729*row['public_instruction_group']
            if cfg['agent']['kwargs']['selection_seed']!=expected:
                raise RuntimeError('Pre-heldout fixed group seed differs from concrete reviewed queue')
            claim=acquire_fair(row)
            if claim is None:continue  # May fit a later fixed slots1 guide row; no outcomes consulted.
            env=os.environ.copy()
            for key in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','all_proxy','ALL_PROXY'):env.pop(key,None)
            env['LITELLM_LOCAL_MODEL_COST_MAP']='True';log=ROOT/'logs'/(row['name']+'.log')
            try:
                with log.open('ab',buffering=0)as stream:
                    # Child holds at stdin until its claim is assigned; exec
                    # then preserves the PID. The unchanged driver acquire is
                    # idempotent for that exact already-owned job/slot claim.
                    child=subprocess.Popen(['/bin/bash','-c','read -r admission_release\nexec "$@"',
                        'single-tail-owned-admission',*row['argv_after_root_review']],cwd=ROOT,env=env,
                        stdin=subprocess.PIPE,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
                assigned=adopt(claim['token'],owner_pid=child.pid);children[child.pid]=child
                child.stdin.write(b'admitted\n');child.stdin.flush();child.stdin.close()
                row.update(phase='driver_live',pid=child.pid,reservation=assigned,log=str(log),launched_at=stamp(),six_proxy_variables_unset=True,
                    admission_handoff='atomic acquire -> child waits -> adopt child PID -> release stdin -> exec reviewed driver same PID')
                active+=1
            except Exception as error:
                release(claim['token'],reason='fixed24_spawn_failure_no_retry')
                row.update(phase='terminal_spawn_error',error=type(error).__name__+': '+str(error))
                data.update(phase='paused_new_admission_actual_infrastructure_failure',admission_blocker=dict(name=row['name'],reason=row['error']))
                persist();break
            persist()
        if all(row['phase'].startswith('terminal')for row in rows):
            data.update(phase='all_fixed24_terminal',ended_at=stamp());persist();return
        persist();time.sleep(180)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--launch',action='store_true')
    main(parser.parse_args())
