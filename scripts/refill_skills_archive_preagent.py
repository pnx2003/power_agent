"""One recorded archive transport retry for terminal, unscored preparation failures."""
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

OUTPUT=ROOT/'artifacts/skills_archive_preagent_refills_20261011.json'
ERRORS={'AgentBayImagePullTimeout','AgentBayImagePreflightError','EnvironmentStartTimeoutError'}


def eligible(c):
    if c['status']!='finished' or alive(c.get('pid')) or c.get('archive_preagent_refill'):return None
    paths=list(Path(c['job']).glob('*/result.json'))
    if len(paths)!=1:return None
    result=json.loads(paths[0].read_text())
    error=result.get('exception_info') or {}
    short_read=(error.get('exception_type')=='AssertionError' and 'prepare_skills_public_image_archive.py' in error.get('exception_traceback','') and 'assert target.stat().st_size' in error.get('exception_traceback',''))
    if error.get('exception_type') not in ERRORS and not short_read:return None
    if result.get('agent_execution') is not None or result.get('verifier_result') is not None:return None
    if result.get('agent_result'):return None
    for previous in c.get('previous_infrastructure_attempts',[]):
        for path in Path(previous['job']).glob('*/result.json'):
            prior=json.loads(path.read_text())
            if prior.get('agent_execution') is not None or prior.get('verifier_result') is not None:return None
    cfg=json.loads(Path(c['config']).read_text())
    # Promotion may already have installed archive transport without a refill
    # flag. Retrying that same repaired transport needs a specific new fix,
    # not merely a different subclass name containing "MappedArchive".
    archive_modules=('power_agent.skillsbench_archive_environment:',
                     'power_agent.skillsbench_verifier_mapped_environment:',
                     'power_agent.skillsbench_prepared_network_environment:')
    if cfg['environment']['import_path'].startswith(archive_modules) and not short_read:return None
    return paths[0],result,cfg


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--apply',action='store_true');args=parser.parse_args()
    m=json.loads(MANIFEST.read_text())
    if not args.apply:
        candidates=[dict(task=c['task'],host=c['host'],job=c['job']) for c in m['cells'] if eligible(c)]
        print(json.dumps(dict(mode='review',candidates=candidates)));return
    if not any(eligible(c) for c in m['cells']):
        print(json.dumps(dict(status='no_new_eligible_preagent_failure',record=str(OUTPUT))));return
    native=json.loads((ROOT/'artifacts/skills_archive_environment_native_20261011.json').read_text())
    assert native.get('passed') and native.get('skills_installed')
    pid=m.get('scheduler_pid')
    if alive(pid,b'scripts.run_v83_skillsbench'):
        os.kill(pid,signal.SIGTERM)
        while alive(pid,b'scripts.run_v83_skillsbench'):time.sleep(.1)
    m=json.loads(MANIFEST.read_text());changed=[];front=[]
    for c in m['cells']:
        selected=eligible(c)
        if selected is None:continue
        result_path,result,cfg=selected
        prior={k:c[k] for k in ['job','config','log','pid']}
        prior.update(result_path=str(result_path),result=result,reason='terminal_pre_agent_image_preparation_failure')
        c.setdefault('previous_infrastructure_attempts',[]).append(prior)
        name=cfg['job_name']+'-archive-transport-refill1'
        cfg['job_name']=name;cfg['agents'][0]['concurrency_group']=name
        mapping_file=ROOT/'artifacts/v83_skillsbench_source_20261011/power_agent/skillsbench_verifier_mapped_environment.py'
        cfg['environment']['import_path']=('power_agent.skillsbench_verifier_mapped_environment:SkillsBenchVerifierMappedArchiveEnvironment' if mapping_file.exists() else 'power_agent.skillsbench_archive_environment:SkillsBenchArchiveEnvironment')
        cfg['environment']['kwargs'].update(image_archive_cache=str(ROOT/'artifacts/skills_public_image_cache_20261011'),image_archive_proxy='http://127.0.0.1:7897')
        JobConfig.model_validate(cfg)
        config=ROOT/'artifacts'/f'{name}.json';config.write_text(json.dumps(cfg,indent=2)+'\n')
        c.update(job=str(ROOT/'jobs'/name),config=str(config),log=str(ROOT/'logs'/f'{name}.log'),pid=None,status='prepared',archive_preagent_refill=1,preparation_transport='unchanged_public_archive_via_SDK_OSS')
        front.append(c)
        changed.append(dict(task=c['task'],host=c['host'],previous_job=prior['job'],previous_config=prior['config'],config=str(config),previous_exception=result['exception_info']['exception_type'],agent_started_before=False,previous_reward=None))
    front_tasks={c['task'] for c in front};m['cells']=front+[c for c in m['cells'] if c['task'] not in front_tasks]
    m['archive_preagent_refills_added_at']=datetime.now(timezone.utc).isoformat();save(m)
    out=dict(at=datetime.now(timezone.utc).isoformat(),changed=changed,refill_attempts_added=len(changed),new_tasks=0,base_trials_added=0,actor_caps_and_official_timeouts_changed=False,live_actor_or_preparation_jobs_stopped=False,one_archive_refill_per_original_task=True)
    if OUTPUT.exists():
        previous=json.loads(OUTPUT.read_text())
        out['changed']=previous['changed']+changed
        out['refill_attempts_added']=len(out['changed'])
        out['first_batch_at']=previous.get('first_batch_at',previous['at'])
    out['latest_batch_refills_added']=len(changed)
    OUTPUT.write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({k:v for k,v in out.items() if k!='changed'}),flush=True)


if __name__=='__main__':main()
