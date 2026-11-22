"""Predeclared controls and replications, queued behind the active official run."""
import argparse
import copy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import httpx
import yaml

for _key in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','all_proxy','ALL_PROXY'):
    os.environ.pop(_key,None)

ROOT = Path('/cpfs01/pnx/power_agent')
sys.path.insert(0, str(ROOT))
from power_agent.research_sampling_round326 import POLICIES, RANDOM_TRIGGER_RATE
D = ROOT/'artifacts/research_supplement_round326_20261021'
PYTHON = ROOT/'artifacts/clawarena_team_env_round305/bin/python'
SKILLS = ROOT/'artifacts/skillsbench_method_rerun_round322_20261020'
ASSETS = ROOT/'artifacts/skillsbench_official_round312_20261019'
CLAW = ROOT/'artifacts/clawarena_team_method_round325_20261021'
PORT = 18728


def now():
    return datetime.now(timezone.utc).isoformat()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp-'+str(os.getpid()))
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')
    temp.replace(path)


def job_finished(folder,job):
    path=folder/'terminal.json'
    if not path.exists():return False
    result=json.loads(path.read_text())
    return result.get('phase')=='finished' and result.get('completed_units',0)>=len(job.get('tasks',[]))


def subset(names, count):
    names = sorted(names)
    return [names[i*len(names)//count] for i in range(count)]


def prepare():
    if (D/'plan.json').exists():
        return json.loads((D/'plan.json').read_text())
    inventory = json.loads((CLAW/'inventory.json').read_text())
    claw_names = sorted(r['scenario_id'] for r in inventory if r['status']=='queued')
    manifest = json.loads((SKILLS/'manifest.json').read_text())
    skill_rows = [r for r in manifest['rows'] if r['arm']=='thought05' and r['phase']!='resource_blocked']
    skill_names = sorted(r['task'] for r in skill_rows)
    tasks = dict(clawarena=claw_names, skillsbench=skill_names)
    diagnostic = dict(clawarena=subset(claw_names,8), skillsbench=subset(skill_names,24))
    jobs = []

    def add(benchmark, policy, seed, scope='full'):
        names = tasks[benchmark] if scope=='full' else diagnostic[benchmark]
        name = f'{len(jobs)+1:02d}_{benchmark}_{policy}_s{seed}'
        jobs.append(dict(id=name, benchmark=benchmark, policy=policy, seed=seed,
                         scope=scope, tasks=names, phase='queued'))

    for benchmark in ('clawarena','skillsbench'):
        for policy in ('fixed_base','method'):
            add(benchmark,policy,111)
    for benchmark in ('clawarena','skillsbench'):
        add(benchmark,'fixed_general',111)
    for benchmark in ('clawarena','skillsbench'):
        for policy in ('fixed_base','method'):
            add(benchmark,policy,222)
    for policy in ('fixed_explore','recovery_only','length_only','random_trigger',
                   'full_reply_recovery','temperature_only'):
        for benchmark in ('clawarena','skillsbench'):
            add(benchmark,policy,111,'diagnostic')
    plan = dict(at=now(), predecessor=str(CLAW), model='Qwen/Qwen3.5-35B-A3B',
        policies={k:vars(v) for k,v in POLICIES.items()}, jobs=jobs,
        primary_contrast='method minus fixed_base on the same tasks and replicate seed',
        primary_metrics=dict(skillsbench='Official reward, averaged over tasks',
            clawarena='Official paper SMS; round pass rate is secondary'),
        seeds=[111,222], seed_note='Native per-request seeds; async tools and server batching may remain nondeterministic.',
        diagnostic_selection='Alphabetically sorted, equally spaced indices; no outcomes used.',
        diagnostic_tasks=diagnostic, random_trigger_rate=RANDOM_TRIGGER_RATE,
        random_rate_source=dict(run='clawarena_team_paired_round314_20261019',
            manager_replies=938,recovery_replies=157,task_scores_used=False),
        random_control='Bernoulli trigger, frequency matched in expectation; report realized rates.',
        per_backend_concurrency=8, scenario_concurrency=12, vm_workers=12,
        workers='Claw worker pool fixed T0.6/p0 in every condition; intervention is manager-only.',
        budgets='Keep official prompts, skills, verifiers, context/output limits and timeouts.',
        missing='Infrastructure outcomes are unknown. Keep valid zero. Never select best retry.',
        inference_costs='Report physical requests, prompt/cached/output tokens and wall time.',
        statistics='Paired bootstrap over tasks/scenarios, keeping rounds and seeds clustered; exploratory ablations labelled.',
        historical_results='Descriptive only; new causal contrasts use the same corrected adapters.',
        selection='No test-set parameter tuning or post-hoc winner selection.',
        cross_model=dict(phase='blocked', reason='Available authorized services expose the same Qwen model; no second model family has been provisioned.'))
    write(D/'plan.json',plan)
    write(D/'inventory.json', inventory)
    write(D/'skills_template.json', skill_rows)
    for directory, names in {
        'scripts':['run_research_supplement_round326.py','research_sampling_gateway_round326.py',
                   'summarize_research_supplement_round326.py',
                   'clawarena_paired_proxy_round307.py','clawarena_paired_proxy_round314.py',
                   'skillsbench_official_gateway_round310.py','run_skillsbench_retry_round315.py',
                   'run_skillsbench_corrected_round312.py','run_skillsbench_official_round310.py'],
        'power_agent':['research_sampling_round326.py','clawarena_history_round324.py',
                       'clawarena_feedback_signal_round309.py','skillsbench_feedback_signal_round310.py',
                       'responses_compat_round310.py']}.items():
        for name in names:
            target = D/'source'/directory/name
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(ROOT/directory/name,target)
    # Recover the already running tunnel executable, whose on-disk file was removed.
    runtime = D/'assets/runtime'
    runtime.mkdir(parents=True,exist_ok=True)
    for name in ['verifier-tools.tar.gz']:
        (runtime/name).symlink_to(ASSETS/'runtime'/name)
    candidates = [ASSETS/'runtime/chisel']
    for exe in Path('/proc').glob('[0-9]*/exe'):
        try:
            if 'chisel' in os.readlink(exe):
                candidates.append(exe)
        except (FileNotFoundError,PermissionError):
            continue
    source = next((p for p in candidates if p.exists()),None)
    if source is None:
        raise RuntimeError('No running or on-disk chisel executable is available')
    shutil.copyfile(source,runtime/'chisel')
    (runtime/'chisel').chmod(0o700)
    write(D/'asset_repair.json',dict(at=now(),source=str(source),
        action='Restore existing tunnel executable to new campaign assets; preserve historical runs.'))
    return plan


def environment(folder):
    env = dict(os.environ, RESEARCH_GATEWAY_PORT=str(PORT), CLAW_GATEWAY_PORT=str(PORT),
        SKILLSBENCH_GATEWAY_PORT=str(PORT), RESEARCH_JOB_FILE=str(folder/'job.json'),
        CLAW_PAIRED_DEST=str(folder), SKILLSBENCH_RUN_DIR=str(folder),
        CLAW_CONCURRENCY_PER_ARM='24', SKILLSBENCH_CONCURRENCY_PER_ARM='24',
        SKILLSBENCH_CONCURRENCY_PER_BACKEND='8', CATEAM_PROVIDER_TIMEOUT_SEC='1200',
        NO_PROXY='127.0.0.1,localhost',
        CLAW_FEEDBACK_REVISION='round328',
        SKILLSBENCH_REQUIRE_READY_PRIMARY='1',
        SKILLSBENCH_READINESS_FILES=','.join([str(p) for p in SKILLS.glob('backend_readiness*.json')]+[str(D/'backend_readiness_local_round332.json')]))
    for key in ('http_proxy','https_proxy','all_proxy','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY',
                'SKILLSBENCH_BACKEND_ALLOWLIST','SKILLSBENCH_FALLBACK_GATEWAY'):
        env.pop(key,None)
    return env


def gateway_start(folder, env):
    log = (folder/'gateway.log').open('a')
    child = subprocess.Popen([str(PYTHON),str(ROOT/'scripts/research_sampling_gateway_round326.py')],
        cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
    log.close()
    for _ in range(120):
        if child.poll() is not None:
            raise RuntimeError('Research gateway exited; see gateway.log')
        try:
            health = httpx.get(f'http://127.0.0.1:{PORT}/health',trust_env=False,timeout=2).json()
            if not health.get('backends'):
                time.sleep(.5)
                continue
            write(folder/'initial_health.json',health)
            metadata=[]
            with httpx.Client(trust_env=False,timeout=8) as client:
                for backend in health['backends']:
                    info=client.get(backend+'/model_info').json()
                    server=client.get(backend+'/server_info').json()
                    metadata.append(dict(backend=backend,model_path=info.get('model_path'),
                        serving_version=server.get('version'),context_length=server.get('context_length'),
                        has_image_understanding=info.get('has_image_understanding')))
            write(folder/'backend_metadata.json',metadata)
            return child
        except httpx.ConnectError:
            time.sleep(.5)
    child.terminate()
    raise RuntimeError('Research gateway failed to become ready')


def preflight(folder,job):
    if job['benchmark']=='skillsbench':
        return skills_preflight(folder,job)
    suffix = 'main' if job['benchmark']=='clawarena' else '__protocol__'
    tools = [dict(type='function',function=dict(name='Read',description='Read a file.',
        parameters=dict(type='object',properties=dict(file_path=dict(type='string')),required=['file_path'])))]
    messages = [dict(role='user',content='Use Read to read /workspace/check.txt. Make the tool call now.')]
    url = f'http://127.0.0.1:{PORT}/thought05/{suffix}/v1/chat/completions'
    with httpx.Client(trust_env=False,timeout=180) as client:
        r = client.post(url,json=dict(model='Qwen/Qwen3.5-35B-A3B',messages=messages,tools=tools,max_tokens=1200))
        r.raise_for_status()
        first = r.json()['choices'][0]['message']
        if not first.get('tool_calls') or not first.get('reasoning_content'):
            raise RuntimeError('Native preflight must produce reasoning and an actual tool call')
        first.pop('reasoning_content',None)
        messages.append(first)
        messages.extend(dict(role='tool',tool_call_id=c['id'],content='file not found: /workspace/check.txt')
                        for c in first['tool_calls'])
        r = client.post(url,json=dict(model='Qwen/Qwen3.5-35B-A3B',messages=messages,tools=tools,max_tokens=1200))
        r.raise_for_status()
    write(folder/'preflight/result.json',dict(at=now(),passed=True,policy=job['policy'],native_seed_accepted=True))
    for name in ['physical_calls.jsonl','sampling_stages.jsonl','research_replies.jsonl',
                 'clawarena_history_normalization.jsonl','clawarena_reasoning_history.jsonl']:
        p=folder/name
        if p.exists():
            p.replace(folder/'preflight'/name)


def skills_preflight(folder,job):
    url=f'http://127.0.0.1:{PORT}/thought05/__protocol__/v1/responses'
    body=dict(model='Qwen/Qwen3.5-35B-A3B',max_output_tokens=2048,
        tools=[dict(type='function',name='Read',description='Read a file.',
            parameters=dict(type='object',properties=dict(file_path=dict(type='string')),required=['file_path']))],
        input=[dict(role='user',content='Use Read to read /workspace/check.txt. After an error, try /workspace/backup.txt. Use one tool call per reply.')])
    with httpx.Client(trust_env=False,timeout=180) as client:
        for turn in range(3):
            response=client.post(url,json=body)
            response.raise_for_status()
            data=response.json()
            calls=[q for q in data['output'] if q['type']=='function_call']
            if turn<2 and not calls:
                raise RuntimeError('Responses preflight did not produce the required tool round trip')
            if not calls:break
            body['input'].extend(calls)
            flattened=[]
            for item in data['output']:
                if item['type']=='reasoning':flattened.extend(p['text'] for p in item['summary'])
                elif item['type']=='message':flattened.extend(p['text'] for p in item['content'])
            body['input'].append(dict(role='assistant',content=[dict(type='output_text',text=t) for t in flattened]))
            body['input'].extend(dict(type='function_call_output',call_id=c['call_id'],
                output='Exit code 1' if turn==0 else 'backup data') for c in calls)
    normalization=[json.loads(l) for l in (folder/'history_normalization.jsonl').read_text().splitlines()]
    if not any(r['restored_assistant_turns'] for r in normalization):
        raise RuntimeError('Responses native reasoning was not restored')
    stages=[json.loads(l) for l in (folder/'sampling_stages.jsonl').read_text().splitlines()]
    if job['policy']=='method' and [r['recovery'] for r in stages[:3]]!=[False,True,False]:
        raise RuntimeError('Public failure must affect exactly the next reply')
    write(folder/'preflight/result.json',dict(at=now(),passed=True,policy=job['policy'],
        protocol='Actual flattened Responses history',native_seed_accepted=True))
    for name in ['physical_calls.jsonl','sampling_stages.jsonl','research_replies.jsonl',
                 'history_normalization.jsonl','assistant_history_replies.jsonl']:
        p=folder/name
        if p.exists():p.replace(folder/'preflight'/name)


def claw_job(folder,job,env,status):
    from clawarena_team.scoring.report import collect_scenario_metadata,build_run_report
    config = yaml.safe_load((CLAW/'thought05/config.yaml').read_text())
    for key in ('llm','vlm'):
        config['model_pool'][key]['api_base']=f'http://127.0.0.1:{PORT}/thought05/pool/v1'
    config['paths']['concurrency']=12
    (folder/'config.yaml').write_text(yaml.safe_dump(config,sort_keys=False))
    model=json.loads((CLAW/'thought05/main_model.json').read_text())
    model['main']['api_base']=f'http://127.0.0.1:{PORT}/thought05/main/v1'
    rows,info=collect_scenario_metadata([folder/'runs'])
    completed={r['scenario_id'] for r in rows}
    pending=[name for name in job['tasks'] if name not in completed]
    if not pending:
        report,markdown=build_run_report(job['id'],rows)
        write(folder/'report.json',report)
        (folder/'report.md').write_text(markdown)
        return dict(phase='finished',pending=[],completed_units=len(job['tasks']))
    for wave in range(3):
        command=[str(PYTHON.parent/'clawarena-team'),'run','-d',str(job.get('dataset_path',ROOT/'third_party/ClawArena/ClawArena-Team/data/clawarena-team')),
                 '-t',','.join(pending),'--config',str(folder/'config.yaml'),'-m',json.dumps(model),
                 '-c',str(job.get('scenario_concurrency',12)),'-o',str(folder/'runs')]
        with (folder/'run.log').open('a') as log:
            child=subprocess.Popen(command,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
        try:
            while child.poll() is None:
                rows,info=collect_scenario_metadata([folder/'runs'])
                write(folder/'progress.json',dict(at=now(),phase='running',wave=wave,child_pid=child.pid,
                    completed_scenarios=len(rows),planned_scenarios=len(job['tasks']),evaluated_rounds=sum(len(r['rounds']) for r in rows)))
                status.update(at=now(),child_pid=child.pid,completed_units=len(rows))
                write(D/'progress.json',status)
                time.sleep(30)
        finally:
            if child.poll() is None:
                child.terminate()
                child.wait(timeout=30)
        rows,info=collect_scenario_metadata([folder/'runs'])
        if rows:
            report,markdown=build_run_report(job['id'],rows)
            write(folder/'report.json',report)
            (folder/'report.md').write_text(markdown)
        completed={r['scenario_id'] for r in rows}
        pending=[name for name in job['tasks'] if name not in completed]
        if not pending:
            break
    return dict(phase='finished' if not pending else 'needs_attention',pending=pending,
                completed_units=len(job['tasks'])-len(pending))


def skills_job(folder,job,env,previous,status):
    if job.get('stream_relay556'):env['SKILLSBENCH_VM_RELAY_SCRIPT']=str(ROOT/'scripts/skillsbench_vm_relay_round556.py')
    templates={r['task']:r for r in json.loads(Path(job.get('skills_template_path',D/'skills_template.json')).read_text())}
    if not (folder/'manifest.json').exists():
        keys=['task','task_path','cpus','memory_mb','agent_timeout_sec','verifier_timeout_sec']
        rows=[dict({k:copy.deepcopy(templates[t][k]) for k in keys},arm='thought05',phase='queued',
                   valid=False,reward=None,attempts=[],attempt_limit=2) for t in job['tasks']]
        write(folder/'manifest.json',dict(run=str(folder),rows=rows,concurrency_per_arm=12,
            adapter='Corrected round322; registered round326 sampling control'))
        for name,source in {'runtime':D/'assets/runtime','runtime.tar.gz':ASSETS/'runtime.tar.gz',
            'tasks.tar.gz':Path(job.get('task_archive_path',ASSETS/'tasks.tar.gz')),
            'tasks_repair_round320.tar.gz':Path(job.get('task_archive_path',ASSETS/'tasks_repair_round320.tar.gz')),
            'official_agent_runtime_round320.tar.gz':ASSETS/'official_agent_runtime_round320.tar.gz',
            'environment_overrides_round320':ASSETS/'environment_overrides_round320'}.items():
            (folder/name).symlink_to(source)
        (folder/'private').mkdir(exist_ok=True)
        secret=folder/'private/network_proxy_round315.json'
        network_config=Path(job.get('skills_network_proxy_path',SKILLS/'private/network_proxy_round315.json'))
        shutil.copyfile(network_config,secret)
        secret.chmod(0o600)
        old=json.loads((previous/'retry_controller_round315.json').read_text())
        # Keep the VM relay's existing key and process. Re-running bootstrap on
        # an already prepared VM would rotate the file key without restarting
        # the bound relay server, leaving every request unauthorized.
        for name,record in old['workers'].items():
            source=previous/'private'/f'{name}.json'
            if name.startswith('thought05-') and source.exists():
                config=json.loads(source.read_text())
                if config['session_id']==record.get('session_id'):
                    config['model_gateway']=f'http://127.0.0.1:{PORT}'
                    target=folder/'private'/source.name
                    write(target,config)
                    target.chmod(0o600)
        write(folder/'retry_controller_round315.json',dict(at=now(),phase='preparing',
            workers={name:dict(session_id=r['session_id']) for name,r in old['workers'].items()
                     if name.startswith('thought05-') and r.get('session_id')}))
        write(folder/'manifest_before_retry_round315.json',dict(rows=rows))
    env.update(SKILLSBENCH_VM_WORKERS_PER_ARM=env.get('RESEARCH_VM_WORKERS','12'), SKILLSBENCH_VM_PREPARATIONS=env.get('SKILLSBENCH_VM_PREPARATIONS','4'),
        SKILLSBENCH_NEW_WORKER_GATEWAY=f'http://127.0.0.1:{PORT}', SKILLSBENCH_RETRY_TAG='research326-'+job['id'],
        SKILLSBENCH_RELIABLE_DOWNLOADS='1',SKILLSBENCH_RUNTIME_ASSET_PROXY='1',
        SKILLSBENCH_AGENT_RUNTIME_CACHE=str(folder/'official_agent_runtime_round320.tar.gz'),
        SKILLSBENCH_TASK_ARCHIVE=str(folder/'tasks_repair_round320.tar.gz'),
        SKILLSBENCH_DOWNLOAD_PROXY_PORT='18844',SKILLSBENCH_REUSE_RUN_DIR=str(previous),
        SKILLSBENCH_REUSE_TUNNEL_DIRS=','.join(map(str,(ASSETS,SKILLS,previous))),
        SKILLSBENCH_KEEP_RETRY_VMS='1',SKILLSBENCH_RETAIN_ALL_VMS='1')
    with (folder/'run.log').open('a') as log:
        child=subprocess.Popen([str(PYTHON),'-u',str(job.get('skills_retry_script',ROOT/'scripts/run_skillsbench_retry_round315.py'))],
            cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
    try:
        while child.poll() is None:
            progress=folder/'progress.json'
            if progress.exists():
                result=json.loads(progress.read_text())
                status.update(at=now(),child_pid=child.pid,completed_units=result['scores']['thought05']['valid'])
                write(D/'progress.json',status)
            time.sleep(30)
    finally:
        if child.poll() is None:
            child.terminate()
            child.wait(timeout=30)
    rows=json.loads((folder/'manifest.json').read_text())['rows']
    pending=[r['task'] for r in rows if not r.get('valid')]
    return dict(phase='finished' if not pending else 'needs_attention',pending=pending,
                completed_units=sum(bool(r.get('valid')) for r in rows),exit_code=child.returncode)


def predecessor_ready():
    correction=D/'correction_queue_round329.json'
    if correction.exists():
        target=Path(json.loads(correction.read_text())['directory'])
        if not (target/'terminal.json').exists():
            return False
    terminal=CLAW/'terminal.json'
    if not terminal.exists():
        return False
    try:
        health=httpx.get('http://127.0.0.1:18726/health',trust_env=False,timeout=3).json()
        return not any(health['active'].values())
    except httpx.ConnectError:
        return True


def run():
    import fcntl
    plan=prepare()
    lock=(D/'campaign.lock').open('w')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    status=dict(at=now(),pid=os.getpid(),phase='waiting_for_current_clawarena',
                predecessor=str(CLAW),planned_jobs=len(plan['jobs']),completed_jobs=0,
                per_backend_concurrency=8)
    write(D/'launch.json',status)
    write(ROOT/'artifacts/research_supplement_current_run.json',dict(status,directory=str(D)))
    while not predecessor_ready():
        status['at']=now()
        write(D/'progress.json',status)
        time.sleep(30)
    # Amendments may be registered while this controller waits for earlier runs.
    plan=prepare()
    status['planned_jobs']=len(plan['jobs'])
    previous=SKILLS
    for job in plan['jobs']:
        folder=D/'jobs'/job['id']
        folder.mkdir(parents=True,exist_ok=True)
        if job_finished(folder,job):
            if job['benchmark']=='skillsbench':previous=folder
            status['completed_jobs']+=1
            continue
        write(folder/'job.json',job)
        shutil.copyfile(D/'inventory.json',folder/'inventory.json')
        status.update(at=now(),phase='running',job=job['id'],policy=job['policy'],
                      benchmark=job['benchmark'],completed_units=0,planned_units=len(job['tasks']))
        write(D/'progress.json',status)
        env=environment(folder)
        gateway=None
        started=time.monotonic()
        write(folder/'execution.json',dict(started_at=now(),controller_pid=os.getpid()))
        try:
            if job['benchmark']=='terminalbench':
                from scripts.run_terminal_research_round335 import run_job
                result=run_job(folder,job,env,status)
            else:
                gateway=gateway_start(folder,env)
                preflight(folder,job)
                status['gateway_pid']=gateway.pid
                write(D/'progress.json',status)
                result=(claw_job(folder,job,env,status) if job['benchmark']=='clawarena'
                        else skills_job(folder,job,env,previous,status))
            write(folder/'terminal.json',dict(at=now(),wall_seconds=time.monotonic()-started,**result))
            if job['benchmark']=='skillsbench':previous=folder
        except Exception as exc:
            write(folder/'terminal.json',dict(at=now(),phase='failed',error=repr(exc)))
            status.update(phase='needs_attention',error=repr(exc))
            write(D/'progress.json',status)
            raise
        finally:
            if gateway:
                gateway.terminate()
                gateway.wait(timeout=30)
        status['completed_jobs']+=1
        subprocess.run([str(PYTHON),str(ROOT/'scripts/summarize_research_supplement_round326.py')],cwd=ROOT,check=True)
    terminals=[json.loads((D/'jobs'/j['id']/'terminal.json').read_text()) for j in plan['jobs']]
    phase='finished' if all(t['phase']=='finished' for t in terminals) else 'needs_attention'
    status.update(at=now(),phase=phase)
    write(D/'progress.json',status)
    write(D/'terminal.json',status)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--prepare-only',action='store_true')
    args=parser.parse_args()
    if args.prepare_only:
        plan=prepare()
        print(json.dumps(dict(directory=str(D),jobs=len(plan['jobs']),
            skillsbench_trials=sum(len(j['tasks']) for j in plan['jobs'] if j['benchmark']=='skillsbench'),
            clawarena_scenarios=sum(len(j['tasks']) for j in plan['jobs'] if j['benchmark']=='clawarena')),indent=2))
    else:
        run()
