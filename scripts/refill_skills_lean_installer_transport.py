"""One authorized original zero-actor installer-transport refill, proof gated."""
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from scripts.run_v83_skillsbench import ROOT,MANIFEST,save
from scripts.run_tb21_v79_sampling import alive
from scripts.analyze_v68_results import result_metadata

OUT=ROOT/'artifacts/skills_lean_round25_installer_transport_once_refill_20261012.json'


def eligible(cell,ready):
    assert cell['task']=='lean4-proof' and cell['status']=='finished' and not alive(cell.get('pid'))
    assert not cell.get('lean_installer_transport_refill')
    assert cell['host']==ready['original_host'] and cell['config']==ready['original_config']
    assert ready['passed'] and ready['native_passed'] and ready['cleanup_complete']
    old=next(Path(cell['job']).glob('*/result.json'));assert str(old)==ready['old_result']
    result=result_metadata(old)
    assert result['reward'] is None and result['agent_execution'] is None and not (result['n_input_tokens'] or result['n_output_tokens'])
    assert 'elan/releases/' in result['exception']['exception_message']
    return old,result


def main():
    for k in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','all_proxy'):os.environ.pop(k,None)
    ready_path=ROOT/'artifacts/skills_lean_round25_installer_transport_refill_readiness_20261012.json'
    ready=json.loads(ready_path.read_text());manifest=json.loads(MANIFEST.read_text());cell=next(c for c in manifest['cells'] if c['task']=='lean4-proof');eligible(cell,ready)
    cfg=json.loads(Path(ready['config']).read_text());job=ROOT/'jobs'/cfg['job_name'];assert not job.exists()
    old_parent=manifest['scheduler_pid']
    if alive(old_parent,b'scripts.run_v83_skillsbench'):
        os.kill(old_parent,signal.SIGTERM)
        while alive(old_parent,b'scripts.run_v83_skillsbench'):time.sleep(.1)
    manifest=json.loads(MANIFEST.read_text());cell=next(c for c in manifest['cells'] if c['task']=='lean4-proof')
    try:
        old,result=eligible(cell,ready)
        archived={k:cell.get(k) for k in ('host','config','job','log','pid','source_snapshot')}
        archived.update(result_path=str(old),raw_reward=result['reward'],actor_execution=result['agent_execution'],usage={k:result[k] for k in ('n_input_tokens','n_output_tokens','n_cache_tokens')},reason='Original resolvedelan4.2.4 installer download failed preactor; exact original public source/binary transport cache, full originalnativebuild/version/library/mapping proof and cleanup passed; authorized unique installertransport infrastructure refill.',native_proof=ready['proof'])
        cell.setdefault('previous_lean_installer_transport_attempts',[]).append(archived)
        cell.update(status='prepared',pid=None,config=ready['config'],job=str(job),log=str(ROOT/'logs'/(cfg['job_name']+'.log')),source_snapshot=ready['source_snapshot'],lean_installer_transport_refill=1)
        save(manifest)
    finally:
        with (ROOT/'logs/v83_skillsbench_scheduler_20261011.log').open('ab') as o:
            child=subprocess.Popen([sys.executable,'-m','scripts.run_v83_skillsbench','--schedule'],cwd=ROOT,stdin=subprocess.DEVNULL,stdout=o,stderr=subprocess.STDOUT,start_new_session=True)
        current=json.loads(MANIFEST.read_text());current['scheduler_pid']=child.pid;save(current)
    report=dict(at=datetime.now(timezone.utc).isoformat(),old_parent=old_parent,new_parent=child.pid,task='lean4-proof',original_host=ready['original_host'],once_transport_refill=1,readiness=str(ready_path),original_attempt=archived,config=ready['config'],source_snapshot=ready['source_snapshot'],original_policy_files_byte_equal=ready['original_policy_files_byte_equal'],original_guide_bytes_equal=True,original_actor_model_seed_caps_officialtime_task_tests_unchanged=True,original87_preserved=True,live_actors_stopped=False,new_baseline_trials=0,automatic_second_transport_refill=False,shared_endpoint_capacity_enforced_by_original_scheduler=True,queue_status='prepared',actor_start_not_claimed=True)
    OUT.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:report[k] for k in ['at','old_parent','new_parent','task','queue_status']}))

if __name__=='__main__':main()
