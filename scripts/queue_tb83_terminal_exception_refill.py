"""Exactly one independent unchanged-policy trial for two audited unscored errors."""
import argparse
import copy
import json
import os
from pathlib import Path
import subprocess
import time
from datetime import datetime,timezone
from scripts.shared_endpoint_actor_reservations import acquire,adopt,release,process_live,snapshot

ROOT=Path('/cpfs01/pnx/power_agent')
MANIFEST=ROOT/'artifacts/tb83_terminal_exception_refill_queue_20261012.json'
PROOF=ROOT/'artifacts/tb83_terminal_transport_exception_audit_20261012.json'
READY=ROOT/'artifacts/tb83_publication_fix_readiness_20261011.json'
TASKS=('circuit-fibsqrt','chess-best-move')


def now():return datetime.now(timezone.utc).isoformat()


def save(data):
    temp=MANIFEST.with_suffix('.tmp');temp.write_text(json.dumps(data,indent=2)+'\n');temp.replace(MANIFEST)


def prepare():
    if MANIFEST.exists():return json.loads(MANIFEST.read_text())
    from harbor.models.job.config import JobConfig
    proof=json.loads(PROOF.read_text());ready=json.loads(READY.read_text())
    assert ready['passed'] and ready['original_frozen_source_files_changed']==[]
    source=Path(ready['source_snapshot'])
    original=json.loads((ROOT/'artifacts/v83_long_reply_launch_20261011.json').read_text())
    cells=[]
    for task in TASKS:
        evidence=next(r for r in proof['rows']if r['task']==task)
        assert evidence['terminal_finished_at'] and not evidence['valid_official_reward_present']
        assert evidence['current_sdk_confirms_session_not_found'] and not evidence['prior_infrastructure_refill_seen']
        assert not evidence['zero_actor_verifier_recovery_supported_by_current_evidence']
        old=next(c for c in original['cells']if c['benchmark']=='tb21' and task in c['tasks'])
        cfg=json.loads(Path(old['config']).read_text());before=copy.deepcopy(cfg)
        name=f'tb21-v83-{task}-terminal-infrarefill1-remote{old["host"]}-20261012'
        assert old['host'] in [145,152]
        agent=cfg['agents'][0];k=agent['kwargs']
        assert agent['override_timeout_sec']==7200 and k['sampling_budget_sec']==7200
        assert k['llm_kwargs']['max_tokens']==80000 and k['meaningful_action_limit']==128
        assert (source/'compiled_training_experience.json').read_bytes()==Path(k['experience_index_path']).read_bytes()
        cfg.update(job_name=name,n_concurrent_trials=1)
        cfg['datasets'][0]['task_names']=[task]
        agent['concurrency_group']=name;agent['import_path']=ready['agent_import_path']
        k['experience_index_path']=str(source/'compiled_training_experience.json')
        # One explicitly authorized refill, no extra automatic actor trial.
        cfg['retry']['max_retries']=0
        old_actor=copy.deepcopy(before['agents'][0]);new_actor=copy.deepcopy(agent)
        for a in [old_actor,new_actor]:
            a.pop('concurrency_group');a.pop('import_path');a['kwargs'].pop('experience_index_path')
        assert old_actor==new_actor and cfg['environment']==before['environment']
        assert cfg['verifier']==before['verifier']
        JobConfig.model_validate(cfg)
        path=ROOT/'artifacts'/f'{name}.json';path.write_text(json.dumps(cfg,indent=2)+'\n')
        cells.append(dict(task=task,host=old['host'],seed=old['seed'],slots=1,
            job=str(ROOT/'jobs'/name),config=str(path),log=str(ROOT/'logs'/f'{name}.log'),
            old_result=evidence['result_path'],old_costs=evidence['usage'],
            old_failure_stage=evidence['actual_failure_stage'],old_error_record=PROOF.as_posix(),
            source_snapshot=str(source),status='prepared',pid=None,reservation_token=None,
            unchanged_actor_policy_verified=True,unchanged_environment_and_verifier_verified=True,
            original_guide_bytes_equal=True,
            configuration_changes=['single selected task/job/concurrency group','validated publication-only wrapper/source',
                'byte-equal guide path to publication-fixed source','job retry max_retries=0 to enforce one new trial'],
            actor_limits=dict(reply_tokens=80000,total_returned_tokens=k['total_token_limit'],
                agent_timeout_sec=7200,sampling_budget_sec=7200,
                sampling_boundary_reserve_sec=k['sampling_boundary_reserve_sec'],
                meaningful_action_limit=k['meaningful_action_limit'],max_turns=k['max_turns'],
                repeated_action_limit=k['repeated_action_limit'])))
    data=dict(created_at=now(),pid=None,phase='prepared',cells=cells,proof=str(PROOF),
        publication_readiness=str(READY),validation_artifact=ready['validation_artifact'],
        canonical_score_manifest_modified=False,original_usage_retained=True,
        new_trials=2,one_trial_per_task=True,automatic_actor_retries=0,
        max_research_slots_per_original_host=2,total_shared_endpoint_cap=4,
        terminal_score_must_be_read_from_new_result=True,true_model_zero_retried=False,
        download_proxy_rule='All six proxy variables removed from controller/child environment')
    save(data);return data


def run():
    for key in ['http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','all_proxy','ALL_PROXY']:os.environ.pop(key,None)
    data=prepare();data.update(pid=os.getpid(),phase='running');save(data)
    while any(c['status']not in ['terminal','launch_failed']for c in data['cells']):
        for cell in data['cells']:
            if cell['status']=='prepared':
                # Every such refill reserves one actual actor; total sharedcap
                # is atomic. No live process is displaced to acquire capacity.
                reg=snapshot();endpoint=f'109.22.128.{cell["host"]}:18600'
                research=sum(r['slots']for r in reg['reservations']if r['endpoint']==endpoint and
                    (r['kind']=='paired-guide-collection' or r['kind']=='tb83-terminal-infrarefill'))
                if research+1>2:continue
                claim=acquire(f'http://{endpoint}/v1',1,cell['job'],'tb83-terminal-infrarefill')
                if claim is None:continue
                cell['reservation_token']=claim['token'];save(data)
                try:
                    with Path(cell['log']).open('ab')as stream:
                        process=subprocess.Popen(['bash',str(ROOT/'scripts/run_tb21_v78_diagnostics.sh'),
                            '--config-plan',cell['config'],'--run'],cwd=ROOT,
                            env=dict(os.environ,V78_SOURCE_SNAPSHOT=cell['source_snapshot']),
                            stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
                    adopt(claim['token'],process.pid)
                    cell.update(pid=process.pid,status='launched',launched_at=now())
                except Exception as error:
                    release(claim['token'],reason='launch_exception_before_actor')
                    cell.update(status='launch_failed',launch_error=type(error).__name__)
                save(data)
            elif cell['status']=='launched' and not process_live(cell['pid']):
                results=list(Path(cell['job']).glob(f'{cell["task"]}__*/result.json'))
                cell.update(status='terminal',terminal_observed_at=now(),new_result_paths=[str(p)for p in results])
                cell['new_usage_records']=[]
                for path in results:
                    r=json.loads(path.read_text());a=r.get('agent_result')or{}
                    cell['new_usage_records'].append(dict(result=str(path),finished_at=r.get('finished_at'),
                        usage={k:a.get(k)for k in ['n_input_tokens','n_cache_tokens','n_output_tokens','cost_usd']},
                        verifier_result=r.get('verifier_result'),exception_info=r.get('exception_info')))
                release(cell['reservation_token'],reason='refill_driver_terminal_process_exited')
                save(data)
        if any(c['status']not in ['terminal','launch_failed']for c in data['cells']):time.sleep(180)
    data.update(phase='terminal',finished_at=now());save(data)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',action='store_true');args=p.parse_args()
    if args.run:run()
    else:
        data=prepare();print(json.dumps(dict(manifest=str(MANIFEST),phase=data['phase'],tasks=list(TASKS))))
