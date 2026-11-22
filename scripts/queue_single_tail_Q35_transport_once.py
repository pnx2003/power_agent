"""One reviewed continuation of the exact thirteen never-started Q35 cells."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import time
from datetime import datetime,timezone

ROOT=Path('/cpfs01/pnx/power_agent')
PLAN=ROOT/'artifacts/single_tail_Q35_transport_once_prepare_round27_20261012.json'
OUTPUT=ROOT/'artifacts/single_tail_Q35_transport_once_queue_round27_20261012.json'
OLD_HELPER=ROOT/'artifacts/single_tail_fixed24_once_continuation_scheduler_source_round26_20261012/scripts/queue_single_tail_fixed24_once_continuation_round26.py'


def utc():return datetime.now(timezone.utc).isoformat()
def read(path):return json.loads(Path(path).read_text())


def control_helper():
    spec=importlib.util.spec_from_file_location('original_Q35_continuation_contract',OLD_HELPER)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def terminal_history(plan,helper):
    seen={};blockers=[]
    for path in plan['prior_histories']:
        q=read(path)
        if helper.process_live(q['pid']):blockers.append('Prior parent still live: '+str(q['pid']))
        for row in q['rows']:
            started=bool(row.get('pid'))or Path(row['trial']).exists()or row['phase']!='queued'
            if not started:continue
            outcome_path=Path(row['trial'])/'single-tail-outcome.json'
            outcome=read(outcome_path)if outcome_path.exists()else{}
            actual=dict(name=row['name'],pid=row.get('pid'),outcome=str(outcome_path),
                        finished_at=outcome.get('finished_at'),cleanup_complete=outcome.get('cleanup_complete'))
            seen[row['name']]=actual
            if helper.process_live(row.get('pid'))or not actual['finished_at']or actual['cleanup_complete']is not True:
                blockers.append('Prior actor not terminal+clean: '+row['name'])
    for row in plan['rows']:
        if row['name']in seen or Path(row['trial']).exists():blockers.append('Original never-started name became started: '+row['name'])
    return list(seen.values()),blockers


def main(args):
    plan=read(PLAN);helper=control_helper();retained,blockers=terminal_history(plan,helper)
    if not args.launch:
        print(json.dumps(dict(prepared_names=[r['name']for r in plan['rows']],handoff_ready=not blockers,
            blockers=blockers,retained_old_attempts=len(retained),actor_calls=0,VM_calls=0),indent=2));return
    if blockers:raise RuntimeError('Prior owned lifecycle or exact unstarted set changed: '+str(blockers))
    if OUTPUT.exists():raise RuntimeError('Once queue already exists; no replay/reload')
    assert len(plan['rows'])==13
    gate=helper.gate('Q35')
    if not gate['ready']:raise RuntimeError('Original real pilot gate not ready')
    rows=[dict(r,phase='queued',pid=None)for r in plan['rows']]
    data=dict(pid=os.getpid(),started_at=utc(),phase='running_original_unstarted_fixed_rows',rows=rows,
        plan=str(PLAN),prior_histories=plan['prior_histories'],original_started_attempts_never_replayed=retained,
        fixed24_names=plan['fixed24_names'],canonical_cell_count=24,automatic_actor_retry=False,
        optional_task162_refill_launched=False,transport_amendment=plan['transport_amendment'])
    children={}
    def save():data['updated_at']=utc();OUTPUT.write_text(json.dumps(data,indent=2)+'\n')
    save()
    while True:
        for r in rows:
            if r['phase']!='driver_live'or helper.process_live(r['pid']):continue
            outcome=read(Path(r['trial'])/'single-tail-outcome.json');classification=helper.classify(outcome)
            r.update(phase='terminal',ended_at=utc(),exit_code=children[r['pid']].poll(),classification=classification)
            if classification['infrastructure_blocker']:
                data.update(phase='paused_new_admission_confirmed_infrastructure_fault',admission_blocker=dict(name=r['name'],reason=classification['infrastructure_blocker']))
            if outcome.get('cleanup_complete')is True:helper.release(r['reservation']['token'],reason='transport_once_originalcell_actual_terminal_and_cleanup')
            save()
        if data['phase']=='paused_new_admission_confirmed_infrastructure_fault':
            if not any(r['phase']=='driver_live'and helper.process_live(r['pid'])for r in rows):return
            save();time.sleep(180);continue
        gate=helper.gate('Q35');data['original_pilot_gate']=gate
        if not gate['ready']:data.update(phase='paused_original_pilot_gate_changed');save();return
        active=sum(r['phase']=='driver_live'and helper.process_live(r['pid'])for r in rows)
        for r in rows:
            if active>=4:break
            if r['phase']!='queued':continue
            if Path(r['trial']).exists():raise RuntimeError('No original trial replay: '+r['name'])
            reservation=helper.claim(r,'Q35')
            if reservation is None:continue
            env=os.environ.copy()
            for key in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','all_proxy','ALL_PROXY'):env.pop(key,None)
            env['LITELLM_LOCAL_MODEL_COST_MAP']='True'
            with (ROOT/'logs'/(r['name']+'-transport-once.log')).open('ab',buffering=0)as stream:
                child=subprocess.Popen(['/bin/bash','-c','read -r admission_release && exec "$@"','single-tail-transport-once',*r['argv']],
                    cwd=ROOT,env=env,stdin=subprocess.PIPE,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
            assigned=helper.adopt(reservation['token'],owner_pid=child.pid);children[child.pid]=child
            child.stdin.write(b'admitted\n');child.stdin.flush();child.stdin.close()
            r.update(phase='driver_live',pid=child.pid,reservation=assigned,launched_at=utc(),six_proxies_unset=True)
            active+=1;save()
        if all(r['phase']=='terminal'for r in rows):data.update(phase='all_thirteen_original_cells_terminal',ended_at=utc());save();return
        save();time.sleep(180)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--launch',action='store_true');main(parser.parse_args())
