"""Owned R31 once data→GPU2 encoding→one CPU pair fit; no actor calls."""
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def stamp():return datetime.now(timezone.utc).isoformat()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
    out=parser.parse_args().output;protocol=json.loads((out/'protocol.json').read_text())
    packet=Path(protocol['packet']);source=out/'frozen_source';path=out/'owned_once_pipeline.json'
    for key in('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','all_proxy'):os.environ.pop(key,None)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='2',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONPATH=str(source))
    report=dict(pid=os.getpid(),started_at=stamp(),phase='waiting_owned_packet_terminal_metadata_split',
        source_snapshot=str(source),actor_API_VM_calls=0,automatic_retries=False,fit_count=1,
        physical_gpu=2,children=[])
    with path.open('x')as target:target.write(json.dumps(report,indent=2)+'\n')
    def save():report['updated_at']=stamp();path.write_text(json.dumps(report,indent=2)+'\n')
    while True:
        status=packet/'launch_status.json'
        if status.exists()and json.loads(status.read_text()).get('stage')=='terminal':break
        time.sleep(180)
    summary=json.loads((packet/'summary.json').read_text())
    failures=[r for r in summary['fragment_receipts']if r.get('error_type')or r.get('process_error_type')]
    if failures or not(packet/'split_metadata.json').exists():
        report.update(phase='terminal_packet_failure_no_fit',finished_at=stamp(),failed_fragments=failures);save();return
    commands=[['scripts.prepare_verified_RL_preact4_round31','--prepare-data'],
              ['scripts.encode_verified_RL_preact4_round31'],['scripts.fit_verified_RL_preact4_round31']]
    for module,*extra in commands:
        argv=[sys.executable,'-m',module,*extra,'--output',str(out)]
        report['phase']='running_'+module.split('.')[-1];logfile=out/(module.split('.')[-1]+'.log')
        with logfile.open('x')as target:
            child=subprocess.Popen(argv,cwd=source,env=env,stdout=target,stderr=subprocess.STDOUT)
            row=dict(pid=child.pid,argv=argv,started_at=stamp(),log=str(logfile));report['children'].append(row);save()
            row.update(exit_code=child.wait(),finished_at=stamp());save()
        if row['exit_code']:
            report.update(phase='terminal_child_failure_no_retry',finished_at=stamp());save();return
    fit=json.loads((out/'fit_manifest.json').read_text())
    report.update(phase='terminal_one_fixed_preaction_pipeline',finished_at=stamp(),
        fit_phase=fit['phase'],optimizer_success=fit.get('optimizer_success'),
        source_weights_deployed=False,validation_used_for_refit=False);save()


if __name__=='__main__':main()
