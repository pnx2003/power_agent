"""Owned once-only data→GPU2 encoding→one CPU fit pipeline, no actors."""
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
    args=parser.parse_args();out=args.output
    protocol=json.loads((out/'protocol.json').read_text());expansion=Path(protocol['expansion'])
    source=out/'frozen_source';path=out/'owned_once_pipeline.json'
    for key in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','all_proxy'):
        os.environ.pop(key,None)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='2',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONPATH=str(source))
    report=dict(pid=os.getpid(),started_at=stamp(),phase='waiting_metadata_split_and_bounded_expansion_terminal',
        source_snapshot=str(source),actor_API_VM_calls=0,automatic_retries=False,hyperparameter_search=False,
        physical_gpu=2,children=[])
    with path.open('x')as target:target.write(json.dumps(report,indent=2)+'\n')
    def save():report['updated_at']=stamp();path.write_text(json.dumps(report,indent=2)+'\n')
    while True:
        status=expansion/'launch_status.json'
        if status.exists() and json.loads(status.read_text()).get('stage')=='terminal':break
        time.sleep(180)
    if not(expansion/'split_metadata.json').exists():
        report.update(phase='terminal_missing_metadata_only_split',finished_at=stamp());save();return
    summary=json.loads((expansion/'summary.json').read_text())
    if summary['actual_compressed_bytes']!=protocol['split_registration']['download']['total_cap'] or any(r.get('error')for r in summary['fragment_receipts']):
        report.update(phase='terminal_expansion_transport_failure',finished_at=stamp(),source_summary=str(expansion/'summary.json'));save();return
    commands=[]
    prepared=out/'data_preparation.json'
    if not prepared.exists():commands.append(['scripts.prepare_verified_RL_pairwise_round30','--prepare-data'])
    elif json.loads(prepared.read_text())['phase']!='public_features_and_independent_labels_prepared':
        report.update(phase='terminal_prior_data_preparation_incomplete',finished_at=stamp());save();return
    commands += [['scripts.encode_verified_RL_pairwise_round30'],['scripts.fit_verified_RL_pairwise_round30']]
    for module,*extra in commands:
        argv=[sys.executable,'-m',module,*extra,'--output',str(out)]
        report['phase']='running_'+module.split('.')[-1]
        logfile=out/(module.split('.')[-1]+'.log')
        with logfile.open('x')as target:
            child=subprocess.Popen(argv,cwd=source,env=env,stdout=target,stderr=subprocess.STDOUT)
            row=dict(pid=child.pid,argv=argv,started_at=stamp(),log=str(logfile));report['children'].append(row);save()
            row.update(exit_code=child.wait(),finished_at=stamp());save()
        if row['exit_code']!=0:
            report.update(phase='terminal_child_failure_no_retry',finished_at=stamp());save();return
    fit=json.loads((out/'fit_manifest.json').read_text())
    report.update(phase='terminal_one_fixed_source_pair_pipeline',finished_at=stamp(),
        fit_phase=fit['phase'],source_weights_deployed=False);save()


if __name__=='__main__':main()
