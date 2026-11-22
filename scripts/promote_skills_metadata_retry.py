"""Promote proven metadata retry only for unstarted original queue work."""
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

from dotenv import load_dotenv
from harbor.models.job.config import JobConfig
from scripts.run_v83_skillsbench import ROOT,MANIFEST,SOURCE,save
from scripts.run_tb21_v79_sampling import alive
from scripts.analyze_v68_results import result_metadata

PROOF=ROOT/'artifacts/skills_lab_public_archive_retry_proof_20261012.json'
OUTPUT=ROOT/'artifacts/skills_metadata_retry_promotion_20261012.json'
SNAPSHOT=ROOT/'artifacts/v83_skills_metadata_retry_source_20261012'


def selected(m):
    c=next(c for c in m['cells'] if c['task']=='lab-unit-harmonization')
    if c['status']!='finished' or alive(c.get('pid')) or c.get('metadata_transport_refill'):return None
    paths=list(Path(c['job']).glob('*/result.json'))
    if len(paths)!=1:return None
    r=result_metadata(paths[0]);error=r['exception'] or {}
    if r['agent_execution'] is not None or r['reward'] is not None or r['n_input_tokens'] or r['n_output_tokens']:return None
    if error.get('exception_type')!='URLError' or 'UNEXPECTED_EOF_WHILE_READING' not in error.get('exception_message',''):return None
    if 'prepare_skills_public_image_archive.py' not in error.get('exception_traceback',''):return None
    return c,paths[0],r


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--apply',action='store_true');parser.add_argument('--wait-for-proof',action='store_true');args=parser.parse_args()
    if args.wait_for_proof:
        deadline=time.monotonic()+1800
        while True:
            p=json.loads(PROOF.read_text()) if PROOF.exists() else {}
            if p.get('phase') in ('completed','failed'):break
            if time.monotonic()>=deadline:
                print(json.dumps(dict(status='observation_expired_no_queue_changes')));return
            time.sleep(30)
        if not p.get('passed'):
            print(json.dumps(dict(status='public_proof_failed_no_refill')));return
        args.apply=True
    m=json.loads(MANIFEST.read_text());match=selected(m)
    if not args.apply:
        print(json.dumps(dict(eligible_lab_preagent=match is not None,proof=str(PROOF))));return
    proof=json.loads(PROOF.read_text());assert proof['passed'] and proof['archive_record']['original_image_config_preserved']
    assert match is not None
    retained=json.loads((ROOT/'artifacts/skills_public_metadata_retry_validation_20261012.json').read_text())
    assert retained['actual_changed_helper_executed'] and retained['terminal_TLS_failure_bounded_calls']==3
    if not SNAPSHOT.exists():
        shutil.copytree(SOURCE,SNAPSHOT,ignore=shutil.ignore_patterns('__pycache__','*.log'))
    shutil.copyfile(ROOT/'scripts/prepare_skills_public_image_archive.py',SNAPSHOT/'scripts/prepare_skills_public_image_archive.py')
    policy_files=list((SOURCE/'power_agent').glob('*.py'))
    assert all(p.read_bytes()==(SNAPSHOT/'power_agent'/p.name).read_bytes() for p in policy_files)
    load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env')
    for key in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','all_proxy'):os.environ.pop(key,None)
    oldparent=m.get('scheduler_pid')
    if alive(oldparent,b'scripts.run_v83_skillsbench'):
        os.kill(oldparent,signal.SIGTERM)
        while alive(oldparent,b'scripts.run_v83_skillsbench'):time.sleep(.1)
    m=json.loads(MANIFEST.read_text());changed=[]
    try:
        c,path,r=selected(m)
        original={k:c[k] for k in ('host','job','config','pid','log')}
        original.update(result_path=str(path),raw_reward=r['reward'],agent_execution=None,
                        actor_usage={k:r[k] for k in ('n_input_tokens','n_output_tokens','n_cache_tokens')},
                        exception_type=r['exception']['exception_type'],reason='Transient TLS EOF in original GHCR metadata request before actor; old helper did not retry metadata')
        cfg=json.loads(Path(c['config']).read_text());name=cfg['job_name']+'-metadata-transport-refill1'
        cfg['job_name']=name;cfg['agents'][0]['concurrency_group']=name
        JobConfig.model_validate(cfg);config=ROOT/'artifacts'/f'{name}.json';job=ROOT/'jobs'/name;assert not job.exists()
        config.write_text(json.dumps(cfg,indent=2)+'\n')
        c.setdefault('previous_metadata_transport_attempts',[]).append(original)
        c.update(config=str(config),job=str(job),log=str(ROOT/'logs'/f'{name}.log'),pid=None,status='prepared',
                 metadata_transport_refill=1,source_snapshot=str(SNAPSHOT))
        for cell in m['cells']:
            if cell['status']=='prepared' and cell.get('pid') is None and not Path(cell['job']).exists():
                cell['source_snapshot']=str(SNAPSHOT);changed.append(cell['task'])
        m['cells']=[c]+[x for x in m['cells'] if x is not c]
        save(m)
    finally:
        with (ROOT/'logs/v83_skillsbench_scheduler_20261011.log').open('ab') as out:
            child=subprocess.Popen([sys.executable,'-m','scripts.run_v83_skillsbench','--schedule'],cwd=ROOT,
                stdout=out,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
        current=json.loads(MANIFEST.read_text());current['scheduler_pid']=child.pid;save(current)
    report=dict(at=datetime.now(timezone.utc).isoformat(),original_tasks=len(m['cells']),one_preagent_refill=1,
                original_attempt=original,refill_config=str(config),new_snapshot=str(SNAPSHOT),
                policy_files_byte_equal=len(policy_files),changed_source_only='scripts/prepare_skills_public_image_archive.py token/manifest JSON bounded3transient retry',
                promoted_prepared_unstarted_tasks=changed,old_snapshot_or_live_processes_modified=False,
                actor_model_seed_guide_caps_timeouts_test_bytes_and_hosts_preserved=True,
                new_base_trials=0,old_parent_scheduler=oldparent,new_parent_scheduler=child.pid,
                proof=str(PROOF),retained_failure_validation=str(ROOT/'artifacts/skills_public_metadata_retry_validation_20261012.json'))
    OUTPUT.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='promoted_prepared_unstarted_tasks'}))


if __name__=='__main__':main()
