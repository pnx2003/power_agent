"""One actual fixed8 method arm; existing baseline retained, no automatic retry."""
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import subprocess
import time

ROOT=Path('/cpfs01/pnx/power_agent')
SOURCE=ROOT/'artifacts/online_pair_judge_late_preaction_source_round32_20261012'
OUT=ROOT/'artifacts/online_pair_judge_fixed8_actual_queue_round32_20261012'
PYTHON='/cpfs01/pnx/miniconda3/envs/tb2.1/bin/python'


def stamp():return datetime.now(timezone.utc).isoformat()


def main():
    for key in('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','all_proxy'):os.environ.pop(key,None)
    manifest=json.loads((SOURCE/'driver-manifest.json').read_text())
    wire=json.loads(Path(manifest['required_tiny_wire_canary']).read_text())
    if wire.get('passed')is not True or wire.get('cleanup_complete')is not True:
        raise RuntimeError('Actual ordinary-chat wire and reservation cleanup not proved')
    OUT.mkdir(exist_ok=False)
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    report=dict(pid=os.getpid(),started_at=stamp(),phase='launching_fixed_all8_once',
        method='same-prefix fourth action with one current-actor pair judge and MH-style acceptance',
        fixed_all8_existing_base_reused=True,baseline_reruns=0,automatic_actor_retries=False,
        endpoint_assignment='153 four even groups /157 four odd groups',
        shared_actor_slots_per_child=1,maximum_concurrent_actor_slots_each_endpoint=4,
        source_snapshot=str(SOURCE),wire=str(manifest['required_tiny_wire_canary']),children=[])
    path=OUT/'owned_queue.json'
    def save():
        report['updated_at']=stamp();tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(report,indent=2)+'\n');tmp.replace(path)
    save();handles=[]
    for item in manifest['trials']:
        config=json.loads(Path(item['configuration']).read_text())
        directory=Path(config['trials_dir'])/config['trial_name']
        if directory.exists():raise RuntimeError('A reviewed fixed trial namespace already exists; refuse replay')
        argv=[PYTHON,'-m','scripts.run_online_pair_judge_late_preaction_trial_round32','--name',item['name'],'--launch']
        logpath=OUT/(item['name']+'.log')
        with logpath.open('x')as log:child=subprocess.Popen(argv,cwd=SOURCE,env=env,stdout=log,stderr=subprocess.STDOUT)
        row=dict(name=item['name'],task=item['task'],pid=child.pid,argv=argv,endpoint=item['endpoint'],
            trial_directory=str(directory),log=str(logpath),started_at=stamp(),phase='child_started')
        report['children'].append(row);handles.append((child,row));save()
    report['phase']='all8_children_live_or_finalizing';save()
    for child,row in handles:
        row.update(exit_code=child.wait(),finished_at=stamp(),phase='child_terminal')
        pathout=Path(row['trial_directory'])/'online-pair-judge-outcome.json'
        # The actual driver owns official validity, fallback and fee evidence.
        if pathout.exists():
            outcome=json.loads(pathout.read_text())
            row.update(outcome=str(pathout),raw_reward=outcome.get('raw_reward'),
                effective_reward=outcome.get('effective_official_reward'),
                cleanup_complete=outcome.get('cleanup_complete'),
                actual_rpc_usage=outcome.get('actual_rpc_usage'))
        save()
    report.update(phase='all8_original_children_terminal',finished_at=stamp(),
        final_valid_cells=sum(r.get('effective_reward')is not None for r in report['children']),
        final_full_passes=sum(r.get('effective_reward')==1 for r in report['children']),
        final_unknown_cells=sum(r.get('effective_reward')is None for r in report['children']))
    save();print(json.dumps(dict(phase=report['phase'],valid=report['final_valid_cells'],passed=report['final_full_passes'],unknown=report['final_unknown_cells'])),flush=True)


if __name__=='__main__':main()
