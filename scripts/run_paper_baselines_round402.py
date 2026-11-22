"""Run one full-author baseline through the existing official harnesses.

The coordinator is local; generation runs on the two explicitly selected
remote Qwen servers. Calibration runs are separate from the nine evaluations.
"""
import argparse
import copy
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
# Preserve the new runtime's transformers while making Harbor/Claw available.
sys.path.append(str(ROOT/'artifacts/clawarena_team_env_round305/lib/python3.12/site-packages'))
sys.path.append('/cpfs01/pnx/miniconda3/envs/tb2.1/lib/python3.12/site-packages')
sys.path.append(str(ROOT/'third_party/ClawArena/ClawArena-Team/src'))
from scripts.run_sentry_baseline_round400 import write, CONFIRM

RUN=ROOT/'artifacts/paper_baselines_round402_20261027'
CAL=ROOT/'artifacts/paper_baselines_round401_20261027/calibration_tasks'
PY=ROOT/'.venvs/paper_baselines_round401/bin/python'
CLASSES={
    'typed_adaptive_stall':'power_agent.tb21_progress_sampling_round355:ProgressSamplingAgent',
    'sentry_author':'power_agent.tb21_sentry_paper_round400:SentryTerminalAgent',
    'gwa_author':'power_agent.tb21_gwa_author_round401:GWATerminalAgent',
    'sentinel_author':'power_agent.tb21_paper_baselines_round401:SentinelTerminalAgent',
    'calibration_actor':'power_agent.tb21_paper_baselines_round401:CalibrationTerminalAgent'}


def freeze(calibration=False):
    source=RUN/('calibration_terminal_source' if calibration else 'terminal_source')
    source.mkdir(parents=True,exist_ok=True)
    with (source/'freeze.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if (source/'ready.json').exists():return source
        shutil.copytree(CONFIRM/'terminal_source',source,ignore=shutil.ignore_patterns('__pycache__'),dirs_exist_ok=True)
        names=['sentry_paper_round400.py','sentry_chat_round400.py','tb21_sentry_paper_round400.py',
            'gwa_author_round401.py','sentinel_author_round401.py','public_trace_round401.py',
            'tb21_gwa_author_round401.py','tb21_paper_baselines_round401.py',
            'tb21_cached_image_round396.py','agentbay_key_pool_round395.py']
        for name in names:shutil.copyfile(ROOT/'power_agent'/name,source/'power_agent'/name)
        authors=source/'third_party/paper_baselines_round400'
        for name in ['Sentry','GWA','sentinel']:
            shutil.copytree(ROOT/'third_party/paper_baselines_round400'/name,authors/name,
                ignore=shutil.ignore_patterns('.git','__pycache__','traces','results','data','assets','node_modules','frontend'),
                dirs_exist_ok=True)
        entry=source/'scripts/terminal_trial_entry_round335.py'
        text=entry.read_text().replace("from power_agent.publication_trace_round186 import",
            "sys.path.append('/cpfs01/pnx/miniconda3/envs/tb2.1/lib/python3.12/site-packages')\n"
            "from power_agent.agentbay_key_pool_round395 import install\ninstall()\n"
            "from power_agent.publication_trace_round186 import")
        entry.write_text(text)
        if calibration:
            templates=json.loads((source/'templates.json').read_text())
            base=templates['financial-document-processor'];new={}
            for task in sorted((CAL/'terminalbench').iterdir()):
                value=copy.deepcopy(base);value['task']['path']=str(task)
                new[task.name]=value
                public=source/'task_public_inputs'/task.name;public.mkdir(parents=True,exist_ok=True)
                for name in ['instruction.md','task.toml']:shutil.copyfile(task/name,public/name)
            write(source/'templates.json',new)
            driver=source/'scripts/tb21_two_machine_round68.py'
            driver.write_text(driver.read_text().replace("TASKS=Path('/cpfs01/pnx/terminal-bench-2-1/tasks')",
                'TASKS=Path('+repr(str(CAL/'terminalbench'))+')'))
        write(source/'ready.json',dict(author_modules=['Sentry','GWA','sentinel'],distillation=False))
    return source


def terminal(job,folder):
    from scripts import run_terminal_research_round335 as runner
    from power_agent import experiment_priority_round376 as priority
    manifest=folder/'terminal_manifest.json'
    attempts={}
    if manifest.exists():
        for row in json.loads(manifest.read_text())['rows']:attempts[row['task']]=attempts.get(row['task'],0)+1
    job=dict(job,source_snapshot=str(freeze(job.get('calibration_collect',False))),
        agent_import_path=CLASSES[job['policy']],attempt_limit=3,native_request_slot_admission=True,
        live_trial_limit=job.get('environment_preparation_limit',job['concurrency']),
        per_backend_live_trial_limit=job.get('environment_preparation_limit',job['concurrency']))
    if job.get('resume_infrastructure_round407'):
        job['unstarted_attempt_offsets']=attempts
    if job.get('calibration_collect'):job['preloaded_image_tasks']=job['tasks']
    else:
        probe=ROOT/'artifacts/tb_image_probe_round396.json'
        job['preloaded_image_tasks']=json.loads(probe.read_text())['coverage']['covered'] if probe.exists() else job.get('preloaded_image_tasks',[])
    original=runner.build_config
    def build(template,job,task,endpoint,name,folder):
        config=original(template,job,task,endpoint,name,folder)
        kw=config['agent']['kwargs']
        if job['policy']=='sentry_author':kw['sentry_playbook_path']=job['sentry_playbook_path']
        elif job['policy']=='gwa_author':kw['embedding_url']=job['embedding_url']
        elif job['policy']=='sentinel_author':kw['calibration_path']=job['calibration_path']
        return config
    runner.build_config=build;runner.TB_PYTHON=PY
    from power_agent.recovery_endpoints_round407 import ready_backends
    runner.ready_states=lambda:ready_backends(job)
    priority.defer=lambda *a,**k:False
    write(folder/'job.json',job)
    env=environment(job)
    return runner.run_job(folder,job,env,{})


def environment(job):
    env=dict(os.environ,RESEARCH_BACKGROUND_JOB='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
        TOKENIZERS_PARALLELISM='false',AGENTBAY_KEY_IDS=','.join(job['key_ids']),AGENTBAY_KEY_SOFT_CAP=str(job.get('agentbay_key_soft_cap',64)),
        PAPER_BASELINES_ACTIVE_QUEUE='round402')
    for key in list(env):
        if key.lower() in ['http_proxy','https_proxy','all_proxy']:env.pop(key)
    return env


def gateway(job,folder):
    from scripts import run_research_supplement_round326 as helper
    helper.D=RUN;helper.PORT=job['port']
    for name in ['assets','skills_template.json']:
        path=RUN/name
        if not path.exists():path.symlink_to(CONFIRM/name,target_is_directory=name=='assets')
    if job['benchmark']=='clawarena':
        inventory=CAL/'claw_inventory.json' if job.get('calibration_collect') else ROOT/'artifacts/research_supplement_round326_20261021/jobs/01_clawarena_fixed_base_s111/inventory.json'
        shutil.copyfile(inventory,folder/'inventory.json')
    env=helper.environment(folder);env.update(environment(job))
    env.update(RESEARCH_VM_WORKERS=str(job['concurrency']),SKILLSBENCH_VM_PREPARATIONS=str(job.get('environment_preparation_limit',2)))
    with (folder/'gateway.log').open('a') as log:
        child=subprocess.Popen([str(PY),str(job.get('gateway_script',ROOT/'scripts/paper_baseline_gateway_round401.py'))],cwd=ROOT,
            env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
    try:
        for _ in range(180):
            if child.poll() is not None:raise RuntimeError('Gateway exited; inspect gateway.log')
            try:
                r=helper.httpx.get(f'http://127.0.0.1:{helper.PORT}/health',timeout=2,trust_env=False)
                if r.status_code==200:break
            except helper.httpx.HTTPError:pass
            time.sleep(.5)
        else:raise RuntimeError('Gateway startup timed out')
        if job['benchmark']=='clawarena':
            # Each Sentry scenario is serial, preserving author playbook order.
            if job['policy']=='sentry_author':
                for task in job['tasks']:
                    result=helper.claw_job(folder,dict(job,tasks=[task],scenario_concurrency=1),env,{})
                    if result['phase']!='finished':return result
                return dict(phase='finished',completed_units=len(job['tasks']))
            return helper.claw_job(folder,dict(job,scenario_concurrency=job['concurrency']),env,{})
        previous=folder/'fresh_worker_origin';(previous/'private').mkdir(parents=True,exist_ok=True)
        if not (previous/'retry_controller_round315.json').exists():write(previous/'retry_controller_round315.json',dict(workers={}))
        manifest=folder/'manifest.json'
        if manifest.exists():
            value=json.loads(manifest.read_text())
            for row in value['rows']:
                if not row.get('valid') and row['phase'] not in ['running','resource_blocked']:
                    row.update(phase='queued',error=None,attempt_limit=len(row.get('attempts',[]))+2)
            write(manifest,value)
        return helper.skills_job(folder,job,env,previous,{})
    finally:
        child.terminate();child.wait(timeout=30)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--job',type=Path,required=True)
    parser.add_argument('--limit',type=int,default=0);parser.add_argument('--stream',action='store_true');args=parser.parse_args()
    from power_agent.qwen_two_node_round411 import job_routes
    job=job_routes(json.loads(args.job.read_text()));folder=args.job.parent
    if (folder/'stop_experiment_round532.json').exists():return
    if args.limit:
        folder=folder/('diagnostic'+str(args.limit));folder.mkdir(parents=True,exist_ok=True)
        job=dict(job,tasks=job['tasks'][:args.limit],sentry_playbook_path=str(folder/'playbook.json'))
    write(folder/'job.json',job)
    with (folder/'coordinator.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        write(folder/'status.json',dict(phase='running',pid=os.getpid(),started=time.time()))
        try:
            if job['policy']=='sentry_author' and not args.stream and not args.limit:
                children=[]
                for index in range(2):
                    sub=folder/('stream'+str(index));sub.mkdir(parents=True,exist_ok=True)
                    stream=dict(job,id=job['id']+'_stream'+str(index),tasks=job['tasks'][index::2],
                        concurrency=1,port=job['port']+30+index,
                        sentry_playbook_path=str(sub/'playbook.json'))
                    write(sub/'job.json',stream)
                    log=(sub/'coordinator.log').open('a')
                    child=subprocess.Popen([str(PY),__file__,'--job',str(sub/'job.json'),'--stream'],
                        cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
                    children.append((child,sub));log.close()
                for child,sub in children:child.wait()
                states=[json.loads((sub/'status.json').read_text()) for _,sub in children]
                result=dict(phase='finished' if all(s['phase']=='finished' for s in states) else 'needs_attention',
                    completed_units=sum(s.get('completed_units',0) for s in states),streams=states,
                    memory_protocol='two independent seeded online streams; one serial writer per playbook')
                if job['benchmark']=='terminalbench':
                    scores={};outcomes={}
                    for _,sub in children:
                        p=sub/'terminal_scores.json'
                        if p.exists():
                            value=json.loads(p.read_text());scores.update(value['scores']);outcomes.update(value['selected_outcomes'])
                    write(folder/'terminal_scores.json',dict(scores=scores,selected_outcomes=outcomes,
                        planned=len(job['tasks']),valid=len(scores),passed=sum(v==1 for v in scores.values())))
            else:
                result=(terminal if job['benchmark']=='terminalbench' else gateway)(job,folder)
            write(folder/'status.json',dict(result,finished=time.time()))
        except Exception as error:
            write(folder/'status.json',dict(phase='needs_attention',error=repr(error),finished=time.time()))
            raise


if __name__=='__main__':main()
