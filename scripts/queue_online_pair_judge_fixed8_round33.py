"""Once fixed-eight admission; shared registry, default prepare only."""
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path('/cpfs01/pnx/power_agent')
SOURCE=ROOT/'artifacts/online_pair_judge_late_preaction_source_round33_20261012'
MANIFEST=SOURCE/'driver-manifest.json'
OUT=ROOT/'artifacts/online_pair_judge_fixed8_owned_queue_round33_20261012.json'


def stamp():return datetime.now(timezone.utc).isoformat()


def run(args):
    manifest=json.loads(MANIFEST.read_text())
    if not args.launch:
        print(json.dumps(dict(phase='prepared_queue_not_launched',source=str(SOURCE),
            trials=[r['name']for r in manifest['trials']],outcome_filename='single-tail-outcome.json',
            shared_slots_per_driver=1,cap_per_endpoint=4,actor_API_VM_calls=0)));return
    if OUT.exists():raise RuntimeError('Preserve original once owned queue; no automatic replay/resume')
    sys.path[:0]=[str(SOURCE),str(ROOT)]
    from scripts.online_pair_judge_support_round33 import validate_public_inputs,native_proof
    for item in manifest['trials']:
        configuration,_,_=validate_public_inputs(manifest,item)
        native_proof(manifest,configuration,launch=True)
        if(Path(configuration['trials_dir'])/configuration['trial_name']).exists():
            raise RuntimeError('Original fixed R33 row was already attempted; no replay')
    wire=json.loads(Path(manifest['required_tiny_wire_canary']).read_text())
    if wire.get('passed')is not True:raise RuntimeError('Actual R32 standard-chat transport canary not passed')
    state=dict(pid=os.getpid(),phase='owned_fixed8_running',started_at=stamp(),
        source_snapshot=str(SOURCE),registration=manifest['registration'],trials=[],
        outcome_filename='single-tail-outcome.json',actor_retry=False,model_or_actor_seed_changed=False)
    def save():
        state['updated_at']=stamp();tmp=OUT.with_suffix('.tmp');tmp.write_text(json.dumps(state,indent=2)+'\n');tmp.replace(OUT)
    save();children=[]
    env=dict(os.environ)
    for key in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','all_proxy'):env.pop(key,None)
    for item in manifest['trials']:
        configuration=json.loads(Path(item['configuration']).read_text())
        directory=Path(configuration['trials_dir'])/configuration['trial_name']
        log=ROOT/'artifacts'/(item['name']+'.owned.log')
        stream=log.open('x')
        argv=[sys.executable,'-m','scripts.run_online_pair_judge_late_preaction_trial_round33','--name',item['name'],'--launch']
        child=subprocess.Popen(argv,cwd=SOURCE,env=env,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
        stream.close()
        row=dict(name=item['name'],task=item['task'],endpoint=item['endpoint'],driver_pid=child.pid,
            phase='driver_started_waiting_shared_admission_or_preparation',outcome=str(directory/'single-tail-outcome.json'),
            configuration=item['configuration'],acceptance_selection_seed=item['acceptance_selection_seed'],
            log=str(log),argv=argv,started_at=stamp())
        state['trials'].append(row);children.append((child,row));save()
    while any(child.poll()is None for child,_ in children):
        for child,row in children:
            row['driver_live']=child.poll()is None
            outcome=Path(row['outcome'])
            if outcome.exists():
                actual=json.loads(outcome.read_text());row.update(actual_phase=actual.get('phase'),
                    raw_reward=actual.get('raw_reward'),effective_official_reward=actual.get('effective_official_reward'),
                    cleanup_complete=actual.get('cleanup_complete'),actual_rpc_usage=actual.get('actual_rpc_usage'))
        save();time.sleep(180)
    for child,row in children:
        row.update(driver_live=False,exit_code=child.returncode,phase='terminal_no_retry')
        outcome=Path(row['outcome'])
        if outcome.exists():
            actual=json.loads(outcome.read_text());row.update(actual_phase=actual.get('phase'),
                raw_reward=actual.get('raw_reward'),effective_official_reward=actual.get('effective_official_reward'),
                cleanup_complete=actual.get('cleanup_complete'),actual_rpc_usage=actual.get('actual_rpc_usage'))
    state.update(phase='terminal_fixed8_no_retry',finished_at=stamp());save()
    print(json.dumps(dict(output=str(OUT),phase=state['phase'],trials=len(state['trials']))))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--launch',action='store_true')
    run(parser.parse_args())
