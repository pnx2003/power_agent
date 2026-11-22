"""One explicit method-only retry for terminal scored attempts with no official tests."""
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import signal
import time
from harbor.models.job.config import JobConfig
from scripts.run_v83_skillsbench import ROOT,MANIFEST,save
from scripts.run_tb21_v79_sampling import alive

OUTPUT=ROOT/'artifacts/skills_verifier_integration_refill_queue_20261011.json'
IMPORT='power_agent.skillsbench_verifier_mapped_environment:SkillsBenchVerifierMappedArchiveEnvironment'


def missing_tests(path):
    evidence=[]
    for name in ['test-stdout.txt','test-stderr.txt']:
        source=path.parent/'verifier'/name
        if not source.exists():continue
        for line in source.read_text(errors='replace').splitlines():
            if '/verifier/' in line and ('file or directory not found:' in line or "can't open file" in line and 'No such file or directory' in line):
                evidence.append(dict(path=str(source),line=line))
    return evidence


def eligible(cell,native):
    if cell['status']!='finished' or alive(cell.get('pid')) or cell.get('verifier_integration_refill'):return None
    paths=list(Path(cell['job']).glob('*/result.json'))
    if len(paths)!=1:return None
    path=paths[0];result=json.loads(path.read_text())
    if result.get('verifier_result') is None or result.get('agent_execution') is None:return None
    if str(path)==native['original_result'] and native.get('mapping_native_passed'):return None
    evidence=missing_tests(path)
    if not evidence:return None
    log=path.parent/'trial.log';deleted=log.exists() and '[agentbay] session deleted' in log.read_text(errors='replace')
    if not deleted:return None
    return path,result,evidence


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--apply',action='store_true');args=parser.parse_args()
    native=json.loads((ROOT/'artifacts/skills_verifier_path_native_20261011.json').read_text())
    assert native.get('mapping_native_passed') and native['test_summary']['tests']>0
    manifest=json.loads(MANIFEST.read_text());selected=[c for c in manifest['cells'] if eligible(c,native)]
    if not args.apply:
        print(json.dumps(dict(mode='review',tasks=[dict(task=c['task'],host=c['host'],job=c['job']) for c in selected],excluded_native_success=native['task'])));return
    if not selected:
        print(json.dumps(dict(status='no_new_eligible_integration_failure',record=str(OUTPUT))));return
    pid=manifest.get('scheduler_pid')
    if alive(pid,b'scripts.run_v83_skillsbench'):
        os.kill(pid,signal.SIGTERM)
        while alive(pid,b'scripts.run_v83_skillsbench'):time.sleep(.1)
    manifest=json.loads(MANIFEST.read_text());changed=[];priority=[]
    for cell in manifest['cells']:
        match=eligible(cell,native)
        if match is None:continue
        path,result,evidence=match
        original={k:cell[k] for k in ['job','config','log','pid']}
        original.update(result_path=str(path),attempt_kind='verifier_integration_failure',reason='Official tests never executed because /verifier path was not mapped to Harbor /tests',raw_reported_verifier=result['verifier_result'],actor_usage={k:result['agent_result'].get(k) for k in ['n_input_tokens','n_output_tokens','n_cache_tokens','cost_usd']},agent_execution=result['agent_execution'],grading_evidence=evidence,original_VM_session_deleted=True)
        cell.setdefault('previous_verifier_integration_attempts',[]).append(original)
        cfg=json.loads(Path(cell['config']).read_text());name=cfg['job_name']+'-verifier-integration-refill1'
        cfg['job_name']=name;cfg['agents'][0]['concurrency_group']=name
        cfg['environment']['import_path']=IMPORT
        cfg['environment']['kwargs'].update(image_archive_cache=str(ROOT/'artifacts/skills_public_image_cache_20261011'),image_archive_proxy='http://127.0.0.1:7897')
        JobConfig.model_validate(cfg);config=ROOT/'artifacts'/f'{name}.json';config.write_text(json.dumps(cfg,indent=2)+'\n')
        cell.update(job=str(ROOT/'jobs'/name),config=str(config),log=str(ROOT/'logs'/f'{name}.log'),pid=None,status='prepared',verifier_integration_refill=1,verifier_directory_mapping='/verifier -> /tests; official tests uploaded only by verifier phase',refill_reason='verifier_integration_failure_with_no_valid_original_score')
        priority.append(cell)
        changed.append(dict(task=cell['task'],host=cell['host'],original_job=original['job'],original_config=original['config'],original_result=str(path),original_reported_verifier=result['verifier_result'],original_actor_usage=original['actor_usage'],new_config=str(config),new_job=cell['job'],grading_evidence=evidence,original_VM_session_deleted=True))
    names={c['task'] for c in priority};manifest['cells']=priority+[c for c in manifest['cells'] if c['task'] not in names]
    manifest['verifier_integration_refills_added_at']=datetime.now(timezone.utc).isoformat();save(manifest)
    output=dict(at=datetime.now(timezone.utc).isoformat(),refills=changed,new_actor_attempts_queued=len(changed),original_task_count=len(manifest['cells']),excluded_native_success=native['task'],original_raw_results_and_costs_preserved=True,new_base_trials=0,actor_model_budget_timeouts_or_hosts_changed=False,live_actor_or_preparation_jobs_stopped=False,one_verifier_integration_refill_per_original_task=True,scope='Explicit rerun of method-only original tasks whose original actor finished but official tests never ran; original VM and complete generated output no longer available. Keep these costs/results distinct from model failures, pre-agent infrastructure failures and independent verifier-only rescoring.')
    if OUTPUT.exists():
        prior=json.loads(OUTPUT.read_text());output['refills']=prior['refills']+changed;output['new_actor_attempts_queued']=len(output['refills'])
    output['latest_batch_refills_added']=len(changed)
    OUTPUT.write_text(json.dumps(output,indent=2)+'\n');print(json.dumps({k:v for k,v in output.items() if k!='refills'}),flush=True)


if __name__=='__main__':main()
