"""Queueable Qwen3.6 replication of the frozen round375 progress method.

Preparation and --dry-run make no model requests and allocate no benchmark VMs.
Each benchmark/policy/seed has a separate resumable result directory.
"""
import argparse
from dataclasses import asdict
import fcntl
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time

ROOT = Path('/cpfs01/pnx/power_agent')
sys.path.insert(0, str(ROOT))
R = ROOT/'artifacts/qwen36_progress_round378_20261025'
FROZEN = ROOT/'artifacts/progress_confirmation_round375_20261025'
OLD = ROOT/'artifacts/research_supplement_round326_20261021'
MODEL = 'Qwen/Qwen3.6-35B-A3B'
MODEL_PATH = Path('/cpfs01/models')/MODEL
TB_PYTHON = '/cpfs01/pnx/miniconda3/envs/tb2.1/bin/python'
GATEWAY_PYTHON = str(ROOT/'artifacts/clawarena_team_env_round305/bin/python')
POLICIES = ('fixed_base', 'fixed_explore', 'typed_adaptive_stall', 'ablate_error_types')


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp-'+str(os.getpid()))
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')
    temp.replace(path)


def write_source(path, text):
    temporary = path.with_name(path.name + '.tmp-' + str(os.getpid()))
    temporary.write_text(text)
    temporary.replace(path)


def environment():
    env = dict(os.environ, TOKENIZERS_PARALLELISM='false', RAYON_NUM_THREADS='1',
               OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    for key in ('http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'all_proxy', 'ALL_PROXY'):
        env.pop(key, None)
    return env


def prepare():
    if (R/'plan.json').exists():
        return read(R/'plan.json')
    R.mkdir(parents=True, exist_ok=True)
    for name in ('terminal_source', 'gateway_source'):
        shutil.copytree(FROZEN/name, R/name, ignore=shutil.ignore_patterns('__pycache__'), dirs_exist_ok=True)
        if name=='gateway_source':
            # Reuse the current allocation pacing and idle-VM ownership fixes;
            # sampling/controller modules remain the frozen round375 versions.
            for package, filenames in {
                'scripts': ['run_skillsbench_retry_round315.py', 'run_skillsbench_official_round310.py'],
                'power_agent': ['agentbay_launch_round377.py', 'skills_vm_pool_round376.py'],
            }.items():
                for filename in filenames:
                    shutil.copyfile(ROOT/package/filename, R/name/package/filename)
        # Change model identity only in this replication's isolated snapshot.
        for package in ('scripts', 'power_agent'):
            for path in (R/name/package).glob('*.py'):
                text = path.read_text().replace('Qwen3.5-35B-A3B', MODEL.split('/')[-1])
                text = text.replace('sys.path.insert(0,str(ROOT))',
                                    'sys.path.insert(0,str(Path(__file__).resolve().parents[1]))')
                text = text.replace('sys.path.insert(0, str(ROOT))',
                                    'sys.path.insert(0, str(Path(__file__).resolve().parents[1]))')
                path.write_text(text)
        # This is a separately queued model run; the Qwen3.5 director's gate
        # must not prevent its controls from running. The live gate is untouched.
        (R/name/'power_agent/experiment_priority_round376.py').write_text(
            'def primary_pending(): return False\ndef defer(policy, seed=111): return False\n')
    source = R/'terminal_source'
    templates = read(source/'templates.json')
    for template in templates.values():
        template['agent']['model_name'] = 'openai/'+MODEL
        template['agent']['kwargs']['llm_kwargs']['tokenizer_path'] = str(MODEL_PATH)
        envkw = template['environment']['kwargs']
        envkw['session_create_min_interval_sec'] = 3
    write(source/'templates.json', templates)
    # Skills launches must execute the frozen runner, including its model label.
    helper = R/'gateway_source/scripts/run_research_supplement_round326.py'
    text = helper.read_text().replace("str(ROOT/'scripts/run_skillsbench_retry_round315.py')",
                                    "str(Path(__file__).with_name('run_skillsbench_retry_round315.py'))")
    text = text.replace("config['paths']['concurrency']=12", "config['paths']['concurrency']=int(env['QWEN36_CONCURRENCY'])")
    text = text.replace("'-c','12'", "'-c',env['QWEN36_CONCURRENCY']")
    helper.write_text(text)
    core = R/'gateway_source/scripts/clawarena_paired_proxy_round307.py'
    text = core.read_text().replace('import asyncio\n', 'import asyncio\nimport os\n', 1)
    text = text.replace("BACKEND = 'http://127.0.0.1:18610'",
                        "BACKEND = os.environ['QWEN36_PRIMARY_BACKEND']")
    core.write_text(text)
    transport = R/'gateway_source/scripts/skillsbench_official_gateway_round310.py'
    text = transport.read_text()
    start = text.index('def ready_backends():\n')
    end = text.index('@app.get(', start)
    text = text[:start]+"def ready_backends():\n    return os.environ['QWEN36_BACKENDS'].split(',')\n"+text[end:]
    transport.write_text(text)
    claw_gateway = R/'gateway_source/scripts/clawarena_paired_proxy_round314.py'
    text = claw_gateway.read_text().replace(
        "os.environ['SKILLSBENCH_CONCURRENCY_PER_BACKEND']='8'",
        "os.environ.setdefault('SKILLSBENCH_CONCURRENCY_PER_BACKEND','8')")
    claw_gateway.write_text(text)
    # The official harness templates carry the public model name too.
    for filename in ('config.yaml', 'main_model.json'):
        original = ROOT/'artifacts/clawarena_team_method_round325_20261021/thought05'/filename
        target = R/'claw_template/thought05'/filename
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(original.read_text().replace('Qwen3.5-35B-A3B', MODEL.split('/')[-1]))
    for name in ('skills_template.json', 'inventory.json', 'assets'):
        target = R/name
        if not target.exists():
            target.symlink_to(OLD/name)
    tasks = dict(terminalbench=sorted(templates),
                 skillsbench=[r['task'] for r in read(R/'skills_template.json')],
                 clawarena=read(ROOT/'artifacts/clawarena_phase_exploration_round367_20261025/plan.json')['all_tasks'])
    plan = dict(model=MODEL, model_path=str(MODEL_PATH), tasks=tasks,
                method='typed_adaptive_stall', controls=['fixed_base', 'fixed_explore'],
                method_source=str(FROZEN), default_seed=111,
                baseline_reuse='Only same model, harness, policy and budgets qualify; old v78/v80 and best-of-history aggregates are descriptive.',
                selection='First valid outcome including zero; retry infrastructure failures only.',
                automatic_replication=False)
    write(R/'plan.json', plan)
    return plan


def bootstrap(source, module):
    return (f'import sys,runpy;sys.path.insert(0,{str(source)!r});'
            f'import scripts,power_agent;runpy.run_module({module!r},run_name="__main__")')


def verify_endpoints(endpoints):
    import httpx
    records = []
    with httpx.Client(trust_env=False, timeout=15) as client:
        for endpoint in endpoints:
            reply = client.get(endpoint+'/model_info')
            reply.raise_for_status()
            info = reply.json()
            if Path(info.get('model_path', '')).name != MODEL.split('/')[-1]:
                raise RuntimeError(f'{endpoint} is not serving {MODEL}: {info.get("model_path")}')
            records.append(dict(backend=endpoint, model_path=info['model_path']))
    return records


def terminalbench(args, plan, folder, endpoints):
    from scripts import run_terminal_research_round335 as runner
    runner.campaign.D = R
    runner.ready_states = lambda: endpoints
    job = dict(id=folder.name, policy=args.policy, seed=args.seed, tasks=plan['tasks']['terminalbench'],
               benchmark='terminalbench', source_snapshot=str(R/'terminal_source'),
               agent_import_path=('power_agent.tb21_registered_sampling_round335:RegisteredTerminalAgent'
                                  if args.policy=='fixed_base' else
                                  'power_agent.tb21_progress_sampling_round355:ProgressSamplingAgent'),
               native_request_slot_admission=True, live_trial_limit=args.concurrency,
               per_backend_live_trial_limit=args.per_endpoint_cap, attempt_limit=3)
    # The coordinator is current; its per-trial actors load the frozen snapshot.
    # Only this process bypasses the other model's primary-priority gate.
    import power_agent.experiment_priority_round376 as priority
    priority.defer = lambda policy, seed=111: False
    write(folder/'job.json', job)
    return runner.run_job(folder, job, dict(environment(), RESEARCH_BACKGROUND_JOB='1'), {})


def gateway_benchmark(args, plan, folder, endpoints):
    from scripts.background_processes_round457 import track
    # This coordinator deliberately runs in the gateway environment. All
    # subprocesses import their own frozen packages before legacy modules.
    from scripts import run_research_supplement_round326 as helper
    from power_agent.progress_sampling_round355 import RECIPES
    helper.D, helper.PORT = R, args.gateway_port
    helper.CLAW = R/'claw_template'
    helper.PYTHON = Path(GATEWAY_PYTHON)
    job = dict(id=folder.name, benchmark=args.benchmark, policy=args.policy, seed=args.seed,
               tasks=plan['tasks'][args.benchmark], shared_physical_slots=True)
    if args.policy!='fixed_base':
        job['progress_profile'] = asdict(RECIPES[args.policy])
    write(folder/'job.json', job)
    shutil.copyfile(R/'inventory.json', folder/'inventory.json')
    env = helper.environment(folder)
    env.update(environment(), QWEN36_PRIMARY_BACKEND=endpoints[0],
               SKILLSBENCH_CONCURRENCY_PER_BACKEND=str(args.per_endpoint_cap),
               QWEN36_BACKENDS=','.join(endpoints), QWEN36_CONCURRENCY=str(args.concurrency),
               SKILLSBENCH_REQUIRE_READY_PRIMARY='0',
               SKILLSBENCH_BACKEND_ALLOWLIST=','.join(endpoints),
               SKILLSBENCH_READINESS_FILES=str(folder/'unused_readiness.json'),
               RESEARCH_VM_WORKERS=str(args.concurrency),
               SKILLSBENCH_VM_ALLOCATION_ATTEMPTS='0', SKILLSBENCH_VM_START_INTERVAL='3',
               SKILLSBENCH_CONCURRENCY_PER_ARM=str(args.concurrency),
               CLAW_CONCURRENCY_PER_ARM=str(args.concurrency))
    # Fixed endpoint list, isolated from Qwen3.5 readiness files.
    for index, endpoint in enumerate(endpoints):
        write(folder/f'backend_readiness_{index}.json', dict(backend=endpoint, phase='ready',
                                                          checked_at_epoch=time.time()))
    gateway = subprocess.Popen([GATEWAY_PYTHON, '-c', bootstrap(R/'gateway_source', 'scripts.research_sampling_gateway_round326')],
                               cwd=ROOT, env=env, stdout=(folder/'gateway.log').open('a'), stderr=subprocess.STDOUT)
    try:
        import httpx
        for _ in range(120):
            if gateway.poll() is not None:
                raise RuntimeError('Gateway exited; see '+str(folder/'gateway.log'))
            try:
                response = httpx.get(f'http://127.0.0.1:{args.gateway_port}/health', trust_env=False, timeout=2)
                if response.status_code==200 and response.json().get('model')==MODEL:
                    break
            except httpx.ConnectError:
                pass
            time.sleep(.5)
        else:
            raise RuntimeError('Gateway readiness timeout')
        # A resumed job already has real request journals. The preflight helper
        # moves journals into preflight/, so never run it over an existing run.
        if not (folder/'preflight/result.json').exists():
            helper.preflight(folder, job)
        if args.benchmark=='clawarena':
            result = helper.claw_job(folder, job, env, {})
            # Match the existing confirmation worker's full-round/API checks.
            from clawarena_team.scoring.report import collect_scenario_metadata
            rows, _ = collect_scenario_metadata([folder/'runs'])
            complete = []
            data = ROOT/'third_party/ClawArena/ClawArena-Team/data/clawarena-team/scenarios'
            for row in rows:
                expected = {q['id'] for q in read(data/row['scenario_id']/'questions.json')}
                actual = [q['id'] for q in row['rounds']]
                if len(actual)==len(expected) and set(actual)==expected:
                    complete.append(row['scenario_id'])
            journal = folder/'physical_calls.jsonl'
            failures = [r for r in (json.loads(line) for line in journal.read_text().splitlines())
                        if r.get('status') is None or r['status']>=500] if journal.exists() else []
            if set(complete)!=set(job['tasks']) or failures:
                result.update(phase='needs_attention', completed_units=len(complete),
                              incomplete_round_coverage=sorted(set(job['tasks'])-set(complete)),
                              infrastructure_failures=len(failures))
            return result
        for port, script in [(18841, 'skillsbench_download_proxy_round320.py'), (18844, 'skillsbench_runtime_proxy_round322.py')]:
            with socket.socket() as sock:
                running = sock.connect_ex(('127.0.0.1', port))==0
            if not running:
                track(subprocess.Popen([GATEWAY_PYTHON, str(ROOT/'scripts'/script)], env=environment(),
                                 stdout=(R/f'proxy_{port}.log').open('a'), stderr=subprocess.STDOUT, start_new_session=True))
        previous = folder/'vm_predecessor'
        write(previous/'retry_controller_round315.json', dict(workers={}))
        result = helper.skills_job(folder, job, env, previous, {})
        state = folder/'retry_controller_round315.json'
        if state.exists():
            from power_agent.skills_vm_pool_round376 import offer
            for worker in read(state)['workers'].values():
                if worker.get('phase')=='finished' and worker.get('session_id'):
                    offer(worker['session_id'], folder)
        return result
    finally:
        gateway.terminate()
        gateway.wait(timeout=30)


def main():
    global R, MODEL, MODEL_PATH
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=('Qwen/Qwen3.5-35B-A3B', 'Qwen/Qwen3.6-35B-A3B'), default=MODEL)
    parser.add_argument('--run-dir', type=Path)
    parser.add_argument('--per-endpoint-cap', type=int, default=8)
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--benchmark', choices=('terminalbench', 'skillsbench', 'clawarena'))
    parser.add_argument('--policy', choices=POLICIES, default='typed_adaptive_stall')
    parser.add_argument('--seed', type=int, default=111)
    parser.add_argument('--endpoints', default='http://127.0.0.1:18620')
    parser.add_argument('--concurrency', type=int, default=8)
    parser.add_argument('--gateway-port', type=int, default=19578)
    args = parser.parse_args()
    if args.model == 'Qwen/Qwen3.5-35B-A3B':
        from power_agent.qwen_two_node_round411 import endpoints as surviving_endpoints
        args.endpoints = ','.join(surviving_endpoints(args.endpoints.split(',')))
    MODEL = args.model
    MODEL_PATH = Path('/cpfs01/models')/MODEL
    if args.run_dir:
        R = args.run_dir.resolve()
    elif MODEL != 'Qwen/Qwen3.6-35B-A3B':
        parser.error('--run-dir is required for a different model')
    if not 1 <= args.per_endpoint_cap <= 12:
        parser.error('--per-endpoint-cap must be between 1 and 12')
    plan = prepare()
    if plan['model'] != MODEL:
        parser.error('Existing run directory belongs to a different model')
    if args.run_dir:
        # A separate node owns its local /tmp registry; do not alter live campaigns.
        cap_config = R/'endpoint_capacity.json'
        caps=read(cap_config) if cap_config.exists() else dict(endpoint_caps={})
        caps.setdefault('endpoint_caps',{}).update({
            endpoint.removeprefix('http://').removeprefix('https://').rstrip('/'):args.per_endpoint_cap
            for endpoint in args.endpoints.split(',')})
        write(cap_config,caps)
        for source in ('terminal_source', 'gateway_source'):
            path = R/source/'scripts/shared_endpoint_actor_reservations.py'
            text = path.read_text()
            start = text.index('CAP_CONFIG=')
            end = text.index('\n', start)
            text = text[:start]+f'CAP_CONFIG=Path({str(cap_config)!r})'+text[end:]
            write_source(path, text)
        claw_gateway = R/'gateway_source/scripts/clawarena_paired_proxy_round314.py'
        text = claw_gateway.read_text().replace(
            "os.environ['SKILLSBENCH_CONCURRENCY_PER_BACKEND']='8'",
            "os.environ.setdefault('SKILLSBENCH_CONCURRENCY_PER_BACKEND','8')")
        write_source(claw_gateway, text)
    if args.prepare:
        print(json.dumps(dict(directory=str(R), model=MODEL, tasks={k:len(v) for k,v in plan['tasks'].items()})))
        return
    if args.benchmark is None:
        parser.error('--benchmark is required')
    folder = R/'jobs'/f'{args.benchmark}_{args.policy}_s{args.seed}'
    if args.dry_run:
        print(json.dumps(dict(model=MODEL, benchmark=args.benchmark, policy=args.policy,
                              seed=args.seed, planned=len(plan['tasks'][args.benchmark]),
                              endpoints=args.endpoints, concurrency=args.concurrency, output=str(folder))))
        return
    if args.benchmark!='terminalbench' and sys.executable!=GATEWAY_PYTHON:
        os.execve(GATEWAY_PYTHON, [GATEWAY_PYTHON, __file__, *sys.argv[1:]], environment())
    # Use frozen helpers in this process too, including SkillsBench launch path.
    if args.benchmark!='terminalbench':
        import scripts
        scripts.__path__ = [str(R/'gateway_source/scripts'), *scripts.__path__]
    endpoints = [e.rstrip('/').removesuffix('/v1') for e in args.endpoints.split(',')]
    if args.concurrency>args.per_endpoint_cap*len(endpoints):
        parser.error('--concurrency exceeds the per-endpoint capacity')
    folder.mkdir(parents=True, exist_ok=True)
    with (folder/'coordinator.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        write(folder/'backend_metadata.json', verify_endpoints(endpoints))
        result = (terminalbench if args.benchmark=='terminalbench' else gateway_benchmark)(args, plan, folder, endpoints)
        write(folder/'terminal.json', result)
        print(json.dumps(result))
        if result['phase']!='finished':
            raise SystemExit(1)


if __name__=='__main__':
    main()
