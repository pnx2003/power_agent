"""Run the reviewed five new seed-role guides once; preserve three reused guides."""
import argparse
import json
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path
from datetime import datetime,timezone

ROOT=Path('/cpfs01/pnx/power_agent')
sys.path[:0]=[str(Path(__file__).resolve().parents[1]),str(ROOT)]
from scripts.shared_endpoint_actor_reservations import process_live,locked_registry,canonical_endpoint,adopt,release

PREPARED=ROOT/'artifacts/single_guide_preselected_q36_prepare_round29_20261012.json'
OUTPUT=ROOT/'artifacts/single_guide_preselected_q36_once_queue_round29_20261012.json'


def utc():return datetime.now(timezone.utc).isoformat()


def read(path):
    path=Path(path)
    if not path.exists():return None
    try:return json.loads(path.read_text())
    except json.JSONDecodeError:return None


def classification(outcome):
    if not outcome:return dict(infrastructure_blocker='Missing actual finalized outcome',valid_reward=None,operational_success=0)
    valid=(outcome.get('official_execution')or{}).get('valid')is True
    timeout=(outcome.get('original_exception')or{}).get('exception_type')=='VerifierTimeoutError'
    scorer=outcome.get('scorer_service_infrastructure_error')
    blocker=('Unexpected actual scorer call/fault'if scorer else
        'Native cleanup not proved'if outcome.get('cleanup_complete')is not True else
        'Actual preparation/official fault other than original verifier time boundary'if not valid and not timeout else None)
    return dict(infrastructure_blocker=blocker,valid_reward=outcome.get('effective_official_reward')if valid else None,
        raw_reward=outcome.get('raw_reward'),original_verifier_deadline_unknown=timeout,
        operational_success=int(valid and outcome.get('effective_official_reward')==1))


def claim(row):
    endpoint=canonical_endpoint(row['endpoint'])
    with locked_registry()as data:
        used=sum(r['slots']for r in data['reservations']if r['endpoint']==endpoint)
        if used+1>4:return None
        reservation=dict(token=uuid.uuid4().hex,endpoint=endpoint,api_base=row['endpoint'],slots=1,
            job=row['name'],kind='single-tail-fair-budget',owner_pid=os.getpid(),acquired_at=utc())
        data['reservations'].append(reservation)
        return dict(reservation)


def main(args):
    prepared=read(PREPARED)
    if not prepared or not prepared.get('passed'):raise RuntimeError('Concrete frozen preparation unavailable')
    if not args.launch:
        print(json.dumps(dict(prepared=str(PREPARED),new_actor_trials=5,reused_original_guides=3,
            actor_API_VM_calls=0,launch_argv=prepared['launch_argv_after_root_review'])));return
    if OUTPUT.exists():raise RuntimeError('Once queue history already exists; no replay/reload')
    rows=[dict(r,phase='queued',pid=None)for r in prepared['rows']if r['new_actor_trial']]
    reused=[r for r in prepared['rows']if not r['new_actor_trial']]
    assert len(rows)==5 and len(reused)==3
    data=dict(pid=os.getpid(),started_at=utc(),phase='running_fixed5_secondary_guides',rows=rows,
        reused_original_guides=reused,original_fixed8_membership=[r['task']for r in prepared['rows']],
        automatic_retries=False,reward_based_order=False,new_base_actor_trials=0,
        source_labels_already_seen_exploratory=True,shared_cap_per_endpoint=4)
    children={}
    def save():
        data['updated_at']=utc()
        OUTPUT.write_text(json.dumps(data,indent=2)+'\n')
    save()
    while True:
        for row in rows:
            if row['phase']!='driver_live'or process_live(row['pid']):continue
            outcome=read(Path(row['trial'])/'single-tail-outcome.json');observed=classification(outcome)
            row.update(phase='terminal',ended_at=utc(),exit_code=children[row['pid']].poll(),
                outcome=str(Path(row['trial'])/'single-tail-outcome.json'),classification=observed)
            if observed['infrastructure_blocker']:
                data.update(phase='paused_new_admission_confirmed_infrastructure_fault',
                    admission_blocker=dict(name=row['name'],reason=observed['infrastructure_blocker']))
            release(row['reservation']['token'],reason='preselected_guide_actual_driver_terminal_all_attempts_retained')
            save()
        if data['phase']=='paused_new_admission_confirmed_infrastructure_fault':
            if not any(r['phase']=='driver_live'and process_live(r['pid'])for r in rows):return
            time.sleep(180);continue
        for row in rows:
            if row['phase']!='queued':continue
            if Path(row['trial']).exists():
                data.update(phase='paused_new_admission_confirmed_infrastructure_fault',admission_blocker=dict(
                    name=row['name'],reason='New once namespace exists; never replay'))
                save();break
            reservation=claim(row)
            if reservation is None:continue
            env=os.environ.copy()
            for key in('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','all_proxy'):env.pop(key,None)
            env['LITELLM_LOCAL_MODEL_COST_MAP']='True'
            log=ROOT/'logs'/(row['name']+'.log')
            try:
                with log.open('ab',buffering=0)as stream:
                    child=subprocess.Popen(['/bin/bash','-c','read -r admission_release\nexec "$@"',
                        'preselected-guide-once',*row['argv_after_root_review']],cwd=ROOT,env=env,
                        stdin=subprocess.PIPE,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
                assigned=adopt(reservation['token'],owner_pid=child.pid)
                children[child.pid]=child
                child.stdin.write(b'admitted\n');child.stdin.flush();child.stdin.close()
                row.update(phase='driver_live',pid=child.pid,reservation=assigned,launched_at=utc(),six_proxies_unset=True)
            except Exception as error:
                release(reservation['token'],reason='Preselected guide spawn failed; no automatic retry')
                row.update(phase='terminal_spawn_error',error=type(error).__name__+': '+str(error))
                data.update(phase='paused_new_admission_confirmed_infrastructure_fault',admission_blocker=dict(
                    name=row['name'],reason=row['error']))
                save();break
            save()
        if all(r['phase'].startswith('terminal')for r in rows):
            data.update(phase='all5_new_guides_terminal',ended_at=utc());save();return
        save();time.sleep(180)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--launch',action='store_true',help='Only after root reviews concrete frozen preparation')
    main(parser.parse_args())
