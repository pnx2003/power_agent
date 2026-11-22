"""Read-only owned pair observer; one frozen CPU readout, never model replay."""
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path('/cpfs01/pnx/power_agent')
DIRECTORY=ROOT/'artifacts/rl_full_vocab_next_token_diagnostic_midpoint_v2_round34_20261012'
OUT=ROOT/'artifacts/full_vocab_next_token_pair_observer_round34_20261012.json'


def stamp():return datetime.now(timezone.utc).isoformat()


def process_state(pid):
    try:return Path(f'/proc/{pid}/stat').read_text().split(') ',1)[1].split()[0]
    except(FileNotFoundError,ProcessLookupError):return 'missing'


def main():
    if OUT.exists():raise RuntimeError('Preserve original once observer receipt')
    for name in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','all_proxy'):os.environ.pop(name,None)
    manifest=json.loads((DIRECTORY/'manifest.json').read_text())
    record=dict(observer_pid=os.getpid(),started_at=stamp(),poll_seconds=180,
        phase='observing_actual_full_vocab_roles',model_GPU_API_VM_fit_download_calls=0,
        automatic_actor_or_forward_retries=False,CPU_readout_retries=False)
    def save():
        record['updated_at']=stamp();temporary=OUT.with_suffix('.tmp')
        temporary.write_text(json.dumps(record,indent=2)+'\n');temporary.replace(OUT)
    while True:
        roles={}
        for role in ('published_start','RL500'):
            path=DIRECTORY/(role+'_full_vocab_forward_manifest.json')
            actual=json.loads(path.read_text())if path.exists()else{}
            pid=actual.get('pid');phase=actual.get('phase')
            files=list((DIRECTORY/(role+'_raw_logits')).glob('*.npy'))
            meta=DIRECTORY/(role+'_full_vocab_targets.jsonl')
            rows=[json.loads(line)for line in meta.read_text().splitlines()]if meta.exists()else[]
            saved=[t for row in rows for t in row.get('targets',[])if t.get('phase')=='saved_raw_full_vocab_logits']
            complete=(phase=='completed_one_role_full_vocab_registered_targets'and actual.get('completed_rows')==16
                and actual.get('saved_vectors')==46 and len(rows)==16 and len(saved)==len(files)==46)
            roles[role]=dict(actual_manifest=str(path),pid=pid,actual_process_state=process_state(pid)if pid else'no_pid',
                phase=phase,completed_contexts=actual.get('completed_rows'),reported_saved_vectors=actual.get('saved_vectors'),
                actual_metadata_contexts=len(rows),actual_saved_vector_files=len(files),actual_metadata_vectors=len(saved),
                complete=complete,error_type=actual.get('error_type'),error=actual.get('error'),
                actual_language_head_dtypes=actual.get('actual_language_and_head_dtype_counts'),
                first_actual_target_metadata=saved[0]if saved else None,
                first_actual_context_devices_and_dtypes={key:rows[0].get(key)for key in ('hidden_dtype','lm_head_output_dtype','stored_logits_dtype')}if rows else None)
        failed=any(r['phase']=='failed_no_automatic_retry'or(r['pid']and r['actual_process_state']in('missing','Z','X')and not r['complete'])for r in roles.values())
        complete=all(r['complete']for r in roles.values())
        record.update(roles=roles,phase='actual_16context_46vector_pair_complete'if complete else'actual_role_failure_preserved'if failed else'observing_actual_full_vocab_roles');save()
        if complete:
            readout=DIRECTORY/'exact_full_vocab_distribution_metrics.json'
            if readout.exists():
                record.update(phase='existing_CPU_readout_preserved_no_replay',readout=str(readout));save();return
            source=Path(manifest['source_snapshot'])
            argv=[sys.executable,'-m','scripts.summarize_full_vocab_next_token_round34','--manifest',str(DIRECTORY/'manifest.json')]
            log=DIRECTORY/'once_CPU_full_vocab_readout.log'
            record.update(phase='once_frozen_CPU_readout_started',CPU_readout_argv=argv,CPU_readout_cwd=str(source),CPU_readout_log=str(log));save()
            with log.open('x')as stream:
                child=subprocess.Popen(argv,cwd=source,stdout=stream,stderr=subprocess.STDOUT)
                record['CPU_readout_pid']=child.pid;save();exit_code=child.wait()
            record.update(phase='completed_once_full_vocab_CPU_readout'if exit_code==0 else'failed_once_CPU_readout_no_retry',
                CPU_readout_exit_code=exit_code,readout=str(readout),finished_at=stamp());save()
            print(json.dumps(dict(observer_pid=os.getpid(),phase=record['phase'],CPU_readout_exit_code=exit_code,readout=str(readout))),flush=True)
            return
        if failed:return
        time.sleep(180)


if __name__=='__main__':main()
