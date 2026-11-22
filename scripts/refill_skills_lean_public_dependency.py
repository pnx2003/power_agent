"""One original Lean pre-actor transport refill, gated by completed native proof."""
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
from scripts.analyze_v68_results import result_metadata
from scripts.run_v83_skillsbench import ROOT,MANIFEST,SOURCE,save
from scripts.run_tb21_v79_sampling import alive

PROOF=ROOT/'artifacts/skills_lean_fixed_toolchain_native_proof_20261012.json'
OUTPUT=ROOT/'artifacts/skills_lean_public_dependency_refill_20261012.json'
SNAPSHOT=ROOT/'artifacts/v83_skills_lean_public_dependency_source_20261012'


def eligible(manifest):
    cell=next(c for c in manifest['cells']if c['task']=='lean4-proof')
    if cell['status']!='finished' or alive(cell.get('pid')) or cell.get('lean_public_dependency_refill'):
        return None
    results=list(Path(cell['job']).glob('*/result.json'))
    if len(results)!=1:
        return None
    result=result_metadata(results[0])
    if result['reward'] is not None or result['agent_execution'] is not None or result['n_input_tokens'] or result['n_output_tokens']:
        return None
    error=result['exception'] or {}
    if error.get('exception_type')!='RuntimeError' or 'elan toolchain install' not in error.get('exception_message','') or 'Timeout was reached' not in error.get('exception_message',''):
        return None
    return cell,results[0],result


def main():
    deadline=time.monotonic()+9000
    while True:
        proof=json.loads(PROOF.read_text())if PROOF.exists()else{}
        if proof.get('phase') in ('completed','native_proof_failed','public_cache_wait_expired_no_VM'):
            break
        if time.monotonic()>deadline:
            print('NATIVE_OBSERVATION_EXPIRED_NO_REFILL');return
        time.sleep(30)
    if not proof.get('passed') or not proof.get('cleanup_complete'):
        print('NATIVE_PROOF_NOT_PASSED_NO_REFILL');return
    manifest=json.loads(MANIFEST.read_text());match=eligible(manifest)
    if match is None:
        print('NO_ELIGIBLE_ORIGINAL_LEAN_PREACTOR_ATTEMPT');return
    cell,oldpath,oldresult=match
    base=Path(cell.get('source_snapshot',str(SOURCE)))
    if not SNAPSHOT.exists():
        shutil.copytree(base,SNAPSHOT,ignore=shutil.ignore_patterns('__pycache__','*.log'))
    files=['power_agent/skillsbench_lean_toolchain_environment.py','scripts/prepare_skills_lean_toolchain.py']
    for name in files:
        shutil.copyfile(ROOT/name,SNAPSHOT/name)
    original_policy=list((base/'power_agent').glob('*.py'))
    assert all(p.read_bytes()==(SNAPSHOT/'power_agent'/p.name).read_bytes()for p in original_policy)
    assert (base/'compiled_skillsbench_experience.json').read_bytes()==(SNAPSHOT/'compiled_skillsbench_experience.json').read_bytes()
    config=json.loads(Path(cell['config']).read_text())
    new=json.loads(json.dumps(config));name=config['job_name']+'-public-toolchain-refill1'
    new['job_name']=name;new['agents'][0]['concurrency_group']=name
    new['environment']['import_path']='power_agent.skillsbench_lean_toolchain_environment:SkillsBenchLeanToolchainArchiveEnvironment'
    JobConfig.model_validate(new)
    oldparent=manifest['scheduler_pid']
    load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env')
    for key in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','all_proxy'):
        os.environ.pop(key,None)
    if alive(oldparent,b'scripts.run_v83_skillsbench'):
        os.kill(oldparent,signal.SIGTERM)
        while alive(oldparent,b'scripts.run_v83_skillsbench'):
            time.sleep(.1)
    manifest=json.loads(MANIFEST.read_text())
    try:
        match=eligible(manifest);assert match is not None
        cell,oldpath,oldresult=match
        job=ROOT/'jobs'/name;assert not job.exists()
        config_path=ROOT/'artifacts'/f'{name}.json';config_path.write_text(json.dumps(new,indent=2)+'\n')
        original={k:cell[k]for k in ('host','config','job','log','pid')}
        original.update(result_path=str(oldpath),raw_reward=oldresult['reward'],actor_execution=oldresult['agent_execution'],
                        usage={k:oldresult[k]for k in ('n_input_tokens','n_output_tokens','n_cache_tokens')},
                        reason='Original pinned Lean public toolchain download timed out during Docker build before actor; original attempt retained.')
        cell.setdefault('previous_lean_public_dependency_attempts',[]).append(original)
        cell.update(status='prepared',pid=None,config=str(config_path),job=str(job),log=str(ROOT/'logs'/f'{name}.log'),
                    lean_public_dependency_refill=1,source_snapshot=str(SNAPSHOT))
        save(manifest)
    finally:
        with (ROOT/'logs/v83_skillsbench_scheduler_20261011.log').open('ab')as out:
            child=subprocess.Popen([sys.executable,'-m','scripts.run_v83_skillsbench','--schedule'],cwd=ROOT,
                stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
        current=json.loads(MANIFEST.read_text());current['scheduler_pid']=child.pid;save(current)
    report=dict(at=datetime.now(timezone.utc).isoformat(),original_tasks=87,once_refill=1,old_attempt=original,
                original_native_proof=str(PROOF),source_snapshot=str(SNAPSHOT),base_source_snapshot=str(base),
                original_policy_files_byte_equal=len(original_policy),frozen_compiled_guide_byte_equal=True,
                only_new_files=files,actor_model_seed_caps_timeouts_original_tests_unchanged=True,
                environment_difference='COPY unchanged fixed original public toolchain before unchanged original elan install/default/version/lake build Library commands',
                new_config=str(config_path),host=cell['host'],old_parent=oldparent,new_parent=child.pid,
                live_runners_stopped=False,new_baseline_trials=0)
    OUTPUT.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))


if __name__=='__main__':main()
