"""One evidenced official-dependency retry; retain original raw score and actor costs."""
import argparse
from datetime import datetime, timezone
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
from scripts.run_v83_skillsbench import ROOT, MANIFEST, SOURCE, save
from scripts.run_tb21_v79_sampling import alive
from scripts.analyze_v68_results import result_metadata

PROOF = ROOT/'artifacts/skills_drone_verifier_python_native_20261012.json'
OUTPUT = ROOT/'artifacts/skills_drone_verifier_dependency_refill_20261012.json'
IMPORT = 'power_agent.skillsbench_verifier_python_environment:SkillsBenchVerifierPythonArchiveEnvironment'


def eligible(m):
    cell=next(c for c in m['cells'] if c['task']=='drone-planning-control')
    if cell['status']!='finished' or alive(cell.get('pid')) or cell.get('verifier_dependency_refill'):
        return None
    paths=list(Path(cell['job']).glob('*/result.json'))
    if len(paths)!=1:return None
    path=paths[0];result=result_metadata(path)
    text=(path.parent/'verifier/test-stdout.txt').read_text(errors='replace')
    if not (result['reward']==0 and result['agent_execution'] and not result['exception'] and
            'Failed to build `scipy==1.13.0`' in text and 'python found: YES 3.13' in text and
            not (path.parent/'verifier/ctrf.json').exists() and
            '[agentbay] session deleted' in (path.parent/'trial.log').read_text(errors='replace')):
        return None
    return cell,path,result


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--apply',action='store_true')
    parser.add_argument('--wait-for-native',action='store_true');args=parser.parse_args()
    if args.wait_for_native:
        deadline=time.monotonic()+2700
        while True:
            proof=json.loads(PROOF.read_text()) if PROOF.exists() else {}
            if proof.get('phase') in ('completed','probe_failed'):
                break
            if time.monotonic()>=deadline:
                print(json.dumps(dict(status='observation_expired_no_queue_mutation',native_still_untouched=True)))
                return
            time.sleep(30)
        if not proof.get('passed'):
            print(json.dumps(dict(status='native_proof_failed_no_refill',phase=proof.get('phase'))))
            return
        args.apply=True
    m=json.loads(MANIFEST.read_text());match=eligible(m)
    proof=json.loads(PROOF.read_text()) if PROOF.exists() else {}
    if not args.apply:
        print(json.dumps(dict(task='drone-planning-control',eligible=match is not None,
                              native_proof_passed=proof.get('passed',False),proof=str(PROOF))))
        return
    assert proof.get('passed') and proof['original_test_bytes_preserved'] and proof['official_tests_collected']
    assert match is not None
    load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env')
    for key in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','all_proxy'):
        os.environ.pop(key,None)
    old_parent=m.get('scheduler_pid')
    if alive(old_parent,b'scripts.run_v83_skillsbench'):
        os.kill(old_parent,signal.SIGTERM)
        while alive(old_parent,b'scripts.run_v83_skillsbench'):time.sleep(.1)
    m=json.loads(MANIFEST.read_text())
    try:
        cell,path,result=eligible(m)
        cfg=json.loads(Path(cell['config']).read_text());oldcfg=json.loads(json.dumps(cfg))
        name=cfg['job_name']+'-verifier-dependency-refill1'
        cfg['job_name']=name;cfg['agents'][0]['concurrency_group']=name
        cfg['environment']['import_path']=IMPORT
        left,right=json.loads(json.dumps(oldcfg)),json.loads(json.dumps(cfg))
        for obj in (left,right):
            obj.pop('job_name');obj['agents'][0].pop('concurrency_group');obj['environment'].pop('import_path')
        assert left==right
        JobConfig.model_validate(cfg)
        config=ROOT/'artifacts'/f'{name}.json';job=ROOT/'jobs'/name;assert not job.exists()
        config.write_text(json.dumps(cfg,indent=2)+'\n')
        shutil.copyfile(ROOT/'power_agent/skillsbench_verifier_python_environment.py',SOURCE/'power_agent/skillsbench_verifier_python_environment.py')
        prior={k:cell[k] for k in ('job','config','log','pid','host')}
        prior.update(result_path=str(path),raw_reward=result['reward'],
                     actor_usage={k:result[k] for k in ('n_input_tokens','n_output_tokens','n_cache_tokens')},
                     agent_execution=result['agent_execution'],official_tests_executed=False,
                     reason='Official uvx chose CPython3.13 incompatible with pinned NumPy1.26.4/SciPy1.13.0 wheels; source build failed before pytest',
                     original_complete_outputs_available=False,original_VM_deleted=True)
        cell.setdefault('previous_verifier_dependency_attempts',[]).append(prior)
        cell.update(config=str(config),job=str(job),log=str(ROOT/'logs'/f'{name}.log'),pid=None,status='prepared',
                    verifier_dependency_refill=1,verifier_dependency_proof=str(PROOF),
                    refill_reason='Official dependency integration failed before any test executed; one evidenced environment-only retry')
        # Explicit anomaly retry gets the same priority convention as previous integration repairs.
        m['cells']=[cell]+[c for c in m['cells'] if c is not cell]
        save(m)
    finally:
        with (ROOT/'logs/v83_skillsbench_scheduler_20261011.log').open('ab') as out:
            child=subprocess.Popen([sys.executable,'-m','scripts.run_v83_skillsbench','--schedule'],cwd=ROOT,
                stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
        current=json.loads(MANIFEST.read_text());current['scheduler_pid']=child.pid;save(current)
    report=dict(at=datetime.now(timezone.utc).isoformat(),task=cell['task'],old_attempt=prior,
                new_config=str(config),new_job=str(job),environment_import_path=IMPORT,
                environment_only_semantic_difference='UV_PYTHON=/usr/bin/python3.12 only at unchanged official test.sh invocation',
                original_model_seed_guide_caps_host_and_official_time_unchanged=True,
                original_raw_results_costs_and_all_test_bytes_preserved=True,
                actor_failure_rerun=False,new_base_trials=0,queued_actor_attempts=1,
                native_proof=str(PROOF),old_parent_scheduler=old_parent,new_parent_scheduler=child.pid,
                live_actor_processes_restarted=False,original_tasks=len(m['cells']))
    OUTPUT.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))


if __name__=='__main__':main()
