"""One local fit after the owned encoder succeeds, no retries or actors."""
import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT=Path('/cpfs01/pnx/power_agent')
OUT=ROOT/'artifacts/tmax_success_density_ratio_round27_20261012'


def live(pid):
    try:
        stat=Path(f'/proc/{pid}/stat').read_text()
    except (FileNotFoundError,ProcessLookupError):
        return False
    return stat.split(') ',1)[1].split()[0]!='Z'


def main():
    env=os.environ.copy()
    for k in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','all_proxy','ALL_PROXY'):
        env.pop(k,None)
    env.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='2')
    launch=json.loads((OUT/'encoding_launch.json').read_text())
    path=OUT/'local_pipeline_owner.json'
    assert not path.exists(), 'Single owner, no duplicated fixed fit'
    record=dict(pid=os.getpid(),encoder_pid=launch['pid'],phase='waiting_owned_encoder',
        started_at=datetime.now(timezone.utc).isoformat(),poll_seconds=180,
        fits_allowed=1,automatic_retry=False,actor_calls=0,service_changed=False)
    def save():
        record['updated_at']=datetime.now(timezone.utc).isoformat()
        path.write_text(json.dumps(record,indent=2)+'\n')
    save()
    while True:
        manifest=OUT/'embedding_manifest.json'
        report=json.loads(manifest.read_text())if manifest.exists()else{}
        record['encoder_phase']=report.get('phase')
        record['completed_unique_inputs']=report.get('completed_unique_inputs')
        save()
        if report.get('phase')=='complete_no_source_fit':
            break
        if not live(launch['pid']):
            record['phase']='encoder_terminal_without_complete_embeddings';save();return
        time.sleep(180)
    argv=['/usr/bin/python3','-u','-m','scripts.fit_tmax_success_density_ratio']
    log=ROOT/'logs/tmax-source-density-fixed-fit-round27-20261012.log'
    with log.open('a')as target:
        child=subprocess.Popen(argv,cwd=ROOT,env=env,stdout=target,stderr=subprocess.STDOUT)
        record.update(phase='one_fixed_source_fit',fit_pid=child.pid,fit_argv=argv,fit_log=str(log));save()
        status=child.wait()
    record.update(phase='fit_process_terminal',fit_exit_code=status,finished_at=datetime.now(timezone.utc).isoformat())
    save()


if __name__=='__main__':
    main()
