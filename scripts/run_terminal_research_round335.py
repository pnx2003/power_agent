"""Run newly registered TerminalBench trials with the frozen official harness."""
import argparse
import asyncio
import copy
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path('/cpfs01/pnx/power_agent')
sys.path.insert(0,str(ROOT))
from scripts import run_research_supplement_round326 as campaign
from scripts.supervise_research_round332 import ready_states

TB_PYTHON=Path('/cpfs01/pnx/miniconda3/envs/tb2.1/bin/python')
SOURCE=campaign.D/'terminal_source_round335'
TAG='terminal_research_round335'


def valid_outcome(path):
    """Return a scoring view; never rewrite the recorded trial outcome.

Harbor excludes verifier timeouts from retries and Mean maps missing rewards
to0. A timeout after pytest actually starts is an official failed rollout,
whereas dependency/setup timeouts remain unknown in our infrastructure layer.
"""
    if not path.exists():return None
    row=json.loads(path.read_text())
    verified=(row.get('phase')=='terminal' and row.get('actual_resources_verified') and row.get('cleanup_complete')
              and row.get('original_official_verifier') and row.get('verifier_stdout_present'))
    if not verified:return None
    error=(row.get('original_exception') or {}).get('exception_type')
    if row.get('raw_reward') in (0,1) and error in (None,'AgentTimeoutError','VerifierTimeoutError'):
        return row
    if error=='VerifierTimeoutError' and row.get('raw_reward') is None:
        stdout=path.parent/'verifier/test-stdout.txt'
        text=stdout.read_text(errors='replace') if stdout.exists() else ''
        if 'test session starts' in text and 'collected ' in text:
            return dict(row,raw_reward=0.,scoring_recorded_raw_reward=None,
                        scoring_basis='Harbor non-retryable verifier execution timeout; Mean maps absent reward to0.',
                        scoring_revision='official_runtime_timeouts_round372')
    return None


def first_valid(manifest):
    result={}
    for row in manifest['rows']:
        outcome=valid_outcome(Path(row['outcome']))
        if row['task'] not in result and outcome is not None:
            result[row['task']]=dict(row,outcome_data=outcome)
    return result


def build_config(template,job,task,endpoint,name,folder):
    source=Path(job.get('source_snapshot',str(SOURCE)))
    config=copy.deepcopy(template)
    config.update(trial_name=name,trials_dir=str(folder/'trials'))
    config['agent'].update(name=job['policy'],concurrency_group=name,
        import_path=job.get('agent_import_path','power_agent.tb21_registered_sampling_round335:RegisteredTerminalAgent'))
    kw=config['agent']['kwargs']
    kw.pop('experiment_arm',None)
    kw.update(registered_policy=job['policy'],api_base=endpoint,sampling_seed=job['seed'],
        repair_index_path=str(source/'repair_memory.json'),
        experience_index_path=str(source/'compiled_training_experience.json'))
    if job.get('policy_overrides'):
        kw['registered_policy_overrides']=copy.deepcopy(job['policy_overrides'])
    config['environment']['import_path']='scripts.hybrid_refill_environment_round302:CachedHybridRefillEnvironment'
    config['environment']['kwargs']['infrastructure_task']=task
    if task in job.get('preloaded_image_tasks', []):
        config['environment']['import_path']='power_agent.tb21_cached_image_round396:PreloadedTerminalEnvironment'
        config['environment']['kwargs'].update(image_id='imgc-0a9mg5mbmb15pawcw',policy_id=None)
    if job.get('cache_transport_round448'):
        kind='PreloadedTransportEnvironment' if task in job.get('preloaded_image_tasks', []) else 'CachedTransportEnvironment'
        config['environment']['import_path']='power_agent.tb21_cache_transport_round448:'+kind
    if job.get('historical_environment_round611'):
        kind='PriorPreloadedEnvironment' if task in job.get('preloaded_image_tasks', []) else 'PriorCachedEnvironment'
        config['environment']['import_path']='power_agent.tb21_historical_environment_round611:'+kind
    return config


def execute_trial(manifest_path,name):
    sys.path[:0]=[str(SOURCE),str(ROOT),'/cpfs01/pnx/terminal-bench-2-1']
    from power_agent.publication_trace_round186 import install_final_only_publication_dump
    install_final_only_publication_dump()
    path=SOURCE/'scripts/tb21_two_machine_round68.py'
    spec=importlib.util.spec_from_file_location('terminal_driver335',path)
    driver=importlib.util.module_from_spec(spec);spec.loader.exec_module(driver)
    driver.SOURCE=SOURCE;driver.MANIFEST=manifest_path
    asyncio.run(driver.trial(name))


def summarize(folder,job,manifest):
    selected=first_valid(manifest)
    passed=sum(r['outcome_data']['raw_reward']==1 for r in selected.values())
    physical=[r['outcome_data']['physical_RPC'] for r in selected.values()]
    costs={k:sum(c.get(k,0) for c in physical) for k in ['requests','responses','known_input_tokens','known_output_tokens']}
    campaign.write(folder/'terminal_scores.json',dict(at=campaign.now(),scores={t:r['outcome_data']['raw_reward'] for t,r in selected.items()},
        selected_outcomes={t:r['outcome'] for t,r in selected.items()},passed=passed,valid=len(selected),planned=len(job['tasks']),
        scoring_revision='official_runtime_timeouts_round372',
        score_notes={t:dict(recorded_raw_reward=None,basis=r['outcome_data']['scoring_basis'])
                     for t,r in selected.items() if r['outcome_data'].get('scoring_revision')},
        valid_rollout_costs=costs,cost_note='All attempted outcomes retained in terminal_manifest.json; aggregate all attempts separately from selected valid rollouts.'))
    return selected


def eligible_backends(job, task, occupied, limit):
    target=job.get('task_endpoints',{}).get(task)
    if target not in occupied and job.get('allow_unavailable_endpoint_failover_round381'):
        target=None
    return [b for b in occupied if occupied[b]<limit and (target is None or b==target)]


def run_job(folder,job,env,status):
    """One writer per batch, including a batch started by rolling dispatch."""
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/'trial_batch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        terminal=folder/'terminal.json'
        if terminal.exists():
            prior=json.loads(terminal.read_text())
            if prior['phase']=='finished' and prior.get('completed_units',0)>=len(job.get('tasks',[])):
                return {k:prior[k] for k in ('phase','pending','completed_units','trial_batch_wall_seconds') if k in prior}
        started=time.monotonic()
        result=_run_job_body(folder,job,env,status)
        result['trial_batch_wall_seconds']=time.monotonic()-started
        campaign.write(terminal,dict(at=campaign.now(),**result))
        return result


def _run_job_body(folder,job,env,status):
    source=Path(job.get('source_snapshot',str(SOURCE)))
    manifest_path=folder/'terminal_manifest.json'
    manifest=json.loads(manifest_path.read_text()) if manifest_path.exists() else dict(rows=[],job=job)
    manifest['job']=copy.deepcopy(job)
    templates=json.loads((source/'templates.json').read_text())
    attempts={t:sum(r['task']==t for r in manifest['rows']) for t in job['tasks']}
    selected=summarize(folder,job,manifest)
    from scripts.shared_endpoint_actor_reservations import process_live, snapshot
    # A corrupt admission registry must stop before spawning a whole wave.
    snapshot()
    attempt_limit=int(job.get('attempt_limit',3))
    attempt_limits={task:attempt_limit+int(job.get('unstarted_attempt_offsets',{}).get(task,0)) for task in job['tasks']}
    live_trial_limit=int(job.get('live_trial_limit',24))
    def recorded_trial_live(row):
        pid=row.get('pid')
        if not process_live(pid):return False
        try:args=(Path('/proc')/str(pid)/'cmdline').read_bytes().split(b'\0')
        except (FileNotFoundError,ProcessLookupError):return False
        return row['name'].encode() in args and str(manifest_path).encode() in args
    class ExistingTrial:
        def __init__(self,row):self.pid=row['pid'];self.row=row;self.returncode=0
        def poll(self):return None if recorded_trial_live(self.row) else self.returncode
    children={r['name']:(ExistingTrial(r),r) for r in manifest['rows']
              if recorded_trial_live(r)}
    last_progress=0
    with campaign.httpx.Client(trust_env=False,timeout=8) as client:
        while True:
            for name,(child,row) in list(children.items()):
                if child.poll() is not None:
                    row['exit_code']=child.returncode
                    del children[name]
            selected=summarize(folder,job,manifest)
            pending=[t for t in job['tasks'] if t not in selected]
            live_tasks={r['task'] for _,r in children.values()}
            occupied={b:sum(r['endpoint']==b+'/v1' for _,r in children.values()) for b in ready_states()}
            for task in pending:
                if any(not Path(p).exists() for p in job.get('task_prerequisites588',{}).get(task,[])):continue
                if job.get('admission_deadline_epoch579') and time.time()>=job['admission_deadline_epoch579']:break
                from scripts.process_admission_round457 import admission_allowed
                if not admission_allowed():break
                from power_agent.experiment_priority_round376 import defer
                if defer(job['policy'],job['seed'],'terminalbench'):break
                if len(children)>=live_trial_limit:break
                if task in live_tasks or attempts[task]>=attempt_limits[task]:continue
                backend_trial_limit=int(job.get('per_backend_live_trial_limit',8))
                available=eligible_backends(job,task,occupied,backend_trial_limit)
                if not available:
                    if task in job.get('task_endpoints',{}):continue
                    break
                endpoint=min(available,key=lambda b:occupied[b])
                # No experiment policy or task score is used for admission.
                attempts[task]+=1
                name=f"tb21-{job['policy']}-{task}-s{job['seed']}-a{attempts[task]}-{TAG}"
                config=build_config(templates[task],job,task,endpoint+'/v1',name,folder)
                config_path=folder/'configs'/(name+'.json');campaign.write(config_path,config)
                row=dict(name=name,arm=job['policy'],task=task,seed=job['seed'],endpoint=endpoint+'/v1',
                    pool='registered335',configuration=str(config_path),outcome=str(folder/'trials'/name/'outcome.json'),attempt=attempts[task])
                if job.get('native_request_slot_admission'):
                    row['native_request_slot_admission']=True
                manifest['rows'].append(row);campaign.write(manifest_path,manifest)
                try:
                    with (folder/(name+'.log')).open('a') as log:
                        child=subprocess.Popen([str(TB_PYTHON),str(source/'scripts/terminal_trial_entry_round335.py'),
                            '--trial',name,'--manifest',str(manifest_path)],cwd=source,env=env,
                            stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                except BlockingIOError:
                    # fork failed: no actor exists and no attempt was executed.
                    manifest['rows'].remove(row);attempts[task]-=1
                    campaign.write(manifest_path,manifest)
                    campaign.write(folder/'admission_retry.json',dict(at=campaign.now(),task=task,
                        error='EAGAIN',attempt_consumed=False,existing_actors_preserved=True))
                    break
                row['pid']=child.pid
                campaign.write(manifest_path,manifest)
                children[name]=(child,row);occupied[endpoint]+=1
            awaiting_assets=any(any(not Path(p).exists() for p in job.get('task_prerequisites588',{}).get(task,[])) for task in pending)
            status.update(at=campaign.now(),completed_units=len(selected),active_trials=len(children),
                phase='running' if children else 'waiting_for_assets' if awaiting_assets else 'waiting_for_backends',completed_jobs=status.get('completed_jobs',0))
            campaign.write(folder/'progress.json',dict(status,completed_tasks=len(selected),planned_tasks=len(job['tasks']),passed_tasks=sum(r['outcome_data']['raw_reward']==1 for r in selected.values())))
            if env.get('RESEARCH_BACKGROUND_JOB')!='1':
                campaign.write(campaign.D/'progress.json',status)
            campaign.write(manifest_path,manifest)
            if not pending and not children:break
            if not children and job.get('admission_deadline_epoch579') and time.time()>=job['admission_deadline_epoch579']:break
            if not children and pending and all(attempts[t]>=attempt_limits[t] for t in pending):break
            time.sleep(10)
    return dict(phase='finished' if not pending else 'needs_attention',pending=pending,completed_units=len(selected))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--trial',required=True);p.add_argument('--manifest',type=Path,required=True)
    args=p.parse_args();execute_trial(args.manifest,args.trial)
