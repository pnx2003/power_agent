"""Continue only reviewed, never-started fixed rows after the old owner exits."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid
from datetime import datetime,timezone
sys.path[:0]=[str(Path(__file__).resolve().parents[1]),'/cpfs01/pnx/power_agent']
from scripts.shared_endpoint_actor_reservations import process_live,locked_registry,canonical_endpoint,adopt,release

ROOT=Path('/cpfs01/pnx/power_agent')


def utc():return datetime.now(timezone.utc).isoformat()


def read(path):
    path=Path(path)
    if not path.exists():return None
    try:return json.loads(path.read_text())
    except json.JSONDecodeError:return None


def paths(role):
    if role=='Q35':
        prepared='single_tail_fair_budget_fixed24_queue_prepare_round26_20261012.json'
        old='single_tail_fair_budget_fixed24_queue_round26_20261012.json'
        scheduler='single_tail_fair_budget_fixed24_scheduler_source_round26_20261012'
    else:
        prepared='single_tail_q36_fixed24_prepare_round26_20261012.json'
        old='single_tail_q36_fixed24_queue_round26_20261012.json'
        scheduler='single_tail_q36_scheduler_source_round26_20261012'
    return dict(prepared=ROOT/'artifacts'/prepared,old=ROOT/'artifacts'/old,
        helper=ROOT/'artifacts'/scheduler/'scripts/single_tail_fair_budget_queue_support.py',
        plan=ROOT/'artifacts'/f'single_tail_{role.lower()}_once_continuation_prepare_round26_20261012.json',
        output=ROOT/'artifacts'/f'single_tail_{role.lower()}_fixed24_once_continuation_round26_20261012.json')


def classify(outcome):
    if not outcome:return dict(operational_success=0,valid_reward=None,unknown_official_reward=True,
        infrastructure_blocker='Missing retained terminal outcome')
    exception=outcome.get('original_exception')or{}
    timeout=exception.get('exception_type')=='VerifierTimeoutError'
    valid=(outcome.get('official_execution')or{}).get('valid')is True
    scorer=outcome.get('scorer_service_infrastructure_error')
    reward=outcome.get('effective_official_reward')
    blocker=('Actual frozen scorer/service error'if scorer else
        'Actual native cleanup not proved'if outcome.get('cleanup_complete')is not True else
        'Official execution invalid for a reason other than declared verifier timeout'if not valid and not timeout else None)
    return dict(operational_success=int(valid and not scorer and reward==1),valid_reward=reward if valid else None,
        unknown_official_reward=reward is None,original_verifier_deadline_reached=timeout,
        timeout_cause='Unknown; no stdout does not identify model/runtime/transport cause'if timeout else None,
        infrastructure_blocker=blocker,raw_reward=outcome.get('raw_reward'))


def old_readback(role):
    p=paths(role);old=read(p['old']);prepared=read(p['prepared'])
    if old is None or prepared is None:raise RuntimeError('Actual original queue/preparation unavailable')
    retained=[];remaining=[];blockers=[]
    for r in old['rows']:
        directory=Path(r['trial']);started=bool(r.get('pid'))or directory.exists()or r['phase']!='queued'
        if started:
            outcome=read(directory/'single-tail-outcome.json')
            classification=classify(outcome)
            retained.append(dict(name=r['name'],pid=r.get('pid'),process_live=process_live(r.get('pid')),
                outcome=str(directory/'single-tail-outcome.json'),finished_at=(outcome or{}).get('finished_at'),
                cleanup_complete=(outcome or{}).get('cleanup_complete'),classification=classification))
            if process_live(r.get('pid'))or not(outcome or{}).get('finished_at')or(outcome or{}).get('cleanup_complete')is not True:
                blockers.append('Old owned driver not finalized and cleaned: '+r['name'])
            if(outcome or{}).get('finished_at')and classification['infrastructure_blocker']:
                blockers.append('Old retained infrastructure fault requires concrete repair: '+r['name']+': '+classification['infrastructure_blocker'])
        else:remaining.append(r['name'])
    if process_live(old.get('pid')):blockers.append('Old scheduler is actually live: '+str(old['pid']))
    assert len(old['rows'])==24 and {r['name']for r in old['rows']}=={r['name']for r in prepared['rows']}
    return dict(old=old,prepared=prepared,retained=retained,remaining=remaining,handoff_ready=not blockers,blockers=blockers)


def gate(role):
    path=paths(role)['helper'];spec=importlib.util.spec_from_file_location('actual_'+role+'_pilot_gate',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module.pilot_gate()


def prepare(role):
    p=paths(role);b=old_readback(role)
    plan=dict(at=utc(),role=role,phase='prepared_no_launch',old_history=str(p['old']),old_owner_pid=b['old']['pid'],
        prepared_fixed24=str(p['prepared']),remaining_names=b['remaining'],remaining_count=len(b['remaining']),
        original_started_attempts_never_replayed=b['retained'],handoff_ready=b['handoff_ready'],handoff_blockers=b['blockers'],
        source_code=str(Path(__file__).resolve()),actual_pilot_gate=gate(role),
        operational_metric='Finalized original trial gets1 only for valid official full reward1; all other finalized outcomes get0. Pending stays pending.',
        unknown_metric='Retain raw/effective null on verifier timeout, valid rewardmean and unknown count separately; not completed-model-test0.',
        pause_change='VerifierTimeoutError alone is the declared time boundary, not confirmed infrastructure. Actual scorer, cleanup, SDK/preparation/dependency/evaluator faults still pause.',
        fixed_original_deadlines_seeds_budget_source_unchanged=True,retries=False,actor_calls=0,VM_calls=0,
        launch_argv_after_root_review=['/cpfs01/pnx/miniconda3/envs/tb2.1/bin/python',str(Path(__file__).resolve()),'--role',role,'--launch'])
    p['plan'].write_text(json.dumps(plan,indent=2)+'\n')
    return plan


def midpoint_priority(role):
    if role!='Q35':return None
    path=ROOT/'artifacts/paired_midpoint_fixed8_continuation_queue_round26_20261012.json';q=read(path)
    if not q or not process_live(q.get('pid'))or q.get('phase')!='running':return None
    from scripts.queue_paired_midpoint_fixed8_continuation import readiness
    for r in q['rows']:
        if r['role']=='Q35'and r['phase']in('queued','waiting_shared_capacity'):
            try:proof=readiness(r)
            except(OSError,ValueError,RuntimeError,KeyError):continue
            return dict(owner_pid=q['pid'],task=r['task'],actual_native_readiness=proof,source=str(path))
    return None


def claim(row,role):
    priority=midpoint_priority(role);endpoint=canonical_endpoint(row['endpoint']);slots=row['reserved_slots']
    with locked_registry()as data:
        used=sum(r['slots']for r in data['reservations']if r['endpoint']==endpoint)
        fair=sum(r['slots']for r in data['reservations']if r['endpoint']==endpoint and r['kind']=='single-tail-fair-budget')
        if used+slots>4 or priority and fair+slots>2:return None
        r=dict(token=uuid.uuid4().hex,endpoint=endpoint,api_base=row['endpoint'],slots=slots,job=row['name'],
            kind='single-tail-fair-budget',owner_pid=os.getpid(),acquired_at=utc(),native_ready_original_midpoint_priority=priority)
        data['reservations'].append(r);return dict(r)


def main(args):
    p=paths(args.role)
    if not args.launch:
        plan=prepare(args.role);print(json.dumps({k:plan[k]for k in('role','remaining_count','handoff_ready','handoff_blockers','launch_argv_after_root_review')},indent=2));return
    plan=read(p['plan'])
    if p['output'].exists():raise RuntimeError('Once continuation history exists; no replay/reload')
    b=old_readback(args.role)
    if b['remaining']!=plan['remaining_names']:raise RuntimeError('Actual unstarted membership changed since concrete review; prepare again for root')
    if not b['handoff_ready']:raise RuntimeError('Old owner/drivers must actually finish and clean before handoff: '+str(b['blockers']))
    rows=[dict(r,phase='queued',pid=None)for r in b['prepared']['rows']if r['name']in plan['remaining_names']]
    data=dict(pid=os.getpid(),role=args.role,started_at=utc(),phase='waiting_actual_pilot_gate',old_history=str(p['old']),
        original_started_attempts_never_replayed=b['retained'],rows=rows,automatic_retry=False,reward_based_order=False,
        fixed24_names=[r['name']for r in b['prepared']['rows']],protocol_amendment=str(ROOT/'artifacts/single_tail_original_deadline_operational_metric_amendment_round26_20261012.json'))
    children={};limit=4 if args.role=='Q35'else 8
    def persist():data['updated_at']=utc();p['output'].write_text(json.dumps(data,indent=2)+'\n')
    persist()
    while True:
        for r in rows:
            if r['phase']!='driver_live'or process_live(r['pid']):continue
            outcome=read(Path(r['trial'])/'single-tail-outcome.json');classification=classify(outcome)
            r.update(phase='terminal',exit_code=children[r['pid']].poll(),ended_at=utc(),classification=classification,
                outcome=str(Path(r['trial'])/'single-tail-outcome.json'))
            if classification['infrastructure_blocker']:
                data.update(phase='paused_new_admission_confirmed_infrastructure_fault',admission_blocker=dict(name=r['name'],reason=classification['infrastructure_blocker']))
            release(r['reservation']['token'],reason='once_continuation_owned_driver_actual_terminal_all_records_retained');persist()
        if data['phase']=='paused_new_admission_confirmed_infrastructure_fault':
            if not any(r['phase']=='driver_live'and process_live(r['pid'])for r in rows):return
            persist();time.sleep(180);continue
        actualgate=gate(args.role);data['pilot_gate']=actualgate
        if not actualgate['ready']:
            data['phase']=actualgate['phase'];persist()
            if actualgate['phase']=='terminal_gate_failure_requires_root_fix':return
            time.sleep(180);continue
        data['phase']='running_original_unstarted_fixed_rows'
        active=sum(r['phase']=='driver_live'and process_live(r['pid'])for r in rows)
        for r in rows:
            if active>=limit:break
            if r['phase']!='queued':continue
            if Path(r['trial']).exists():
                data.update(phase='paused_new_admission_confirmed_infrastructure_fault',admission_blocker=dict(name=r['name'],reason='Original once namespace exists; never replay'));persist();break
            reservation=claim(r,args.role)
            if reservation is None:continue
            env=os.environ.copy()
            for k in('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','all_proxy','ALL_PROXY'):env.pop(k,None)
            env['LITELLM_LOCAL_MODEL_COST_MAP']='True';log=ROOT/'logs'/(r['name']+'.log')
            try:
                with log.open('ab',buffering=0)as stream:
                    child=subprocess.Popen(['/bin/bash','-c','read -r admission_release\nexec "$@"','single-tail-once-continuation',*r['argv_after_root_review']],
                        cwd=ROOT,env=env,stdin=subprocess.PIPE,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
                assigned=adopt(reservation['token'],owner_pid=child.pid);children[child.pid]=child
                child.stdin.write(b'admitted\n');child.stdin.flush();child.stdin.close()
                r.update(phase='driver_live',pid=child.pid,reservation=assigned,launched_at=utc(),six_proxies_unset=True);active+=1
            except Exception as error:
                release(reservation['token'],reason='once_continuation_spawn_failure_no_retry')
                r.update(phase='terminal_spawn_error',error=type(error).__name__+': '+str(error))
                data.update(phase='paused_new_admission_confirmed_infrastructure_fault',admission_blocker=dict(name=r['name'],reason=r['error']));persist();break
            persist()
        if all(r['phase'].startswith('terminal')for r in rows):data.update(phase='all_original_fixed24_rows_terminal',ended_at=utc());persist();return
        persist();time.sleep(180)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--role',choices=['Q35','Q36'],required=True);parser.add_argument('--launch',action='store_true');main(parser.parse_args())
