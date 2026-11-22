"""Prepare/run official-code Sentry on frozen benchmark task sets, seed 111.

Each benchmark runs tasks serially, in a frozen seeded order, so cross-task
playbook updates have a defined causal order. Existing results are untouched.
"""
import argparse
import copy
import json
import os
from pathlib import Path
import random
import shutil
import sys
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RUN = ROOT / 'artifacts/paper_baselines_round400_20261027'
CONFIRM = ROOT / 'artifacts/progress_confirmation_round375_20261025'


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp-' + str(os.getpid()))
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def prepare():
    plan_path = RUN / 'plan.json'
    if plan_path.exists():
        return json.loads(plan_path.read_text())
    tb_source = CONFIRM / 'terminal_source'
    tb_tasks = list(json.loads((tb_source / 'templates.json').read_text()))
    old_plan = json.loads((CONFIRM / 'plan.json').read_text())
    skills_tasks = old_plan['skills_jobs'][0]['tasks']
    claw_plan = json.loads((ROOT / 'artifacts/clawarena_phase_exploration_round367_20261025/plan.json').read_text())
    tasks = dict(terminalbench=tb_tasks, skillsbench=skills_tasks, clawarena=claw_plan['all_tasks'])
    jobs = []
    for benchmark, names in tasks.items():
        names = list(names)
        random.Random(111).shuffle(names)
        folder = RUN / 'jobs' / (benchmark + '_sentry_author_s111')
        job = dict(id=folder.name, benchmark=benchmark, policy='sentry_author', seed=111,
            tasks=names, actor_temperature=.7, total_output_budget=1000000000,
            sentry_playbook_path=str(folder / 'playbook.json'), phase='ready_not_started',
            implementation='unmodified_official_Sentry_v0.11.0_with_harness_adapter',
            task_agent_cap='benchmark cap retained; differs from paper.yaml task_agent.max_tokens=384',
            memory_protocol='empty initially; serial task order; verified online updates; isolated per benchmark/model/seed')
        write(folder / 'job.json', job)
        jobs.append(job)
    plan = dict(seed=111, jobs=jobs, old_heuristic_scores_reused=False,
        old_baselines='recent_window5, normalized_cycle5, sentry_gate5 remain heuristic controls',
        source='https://github.com/nuglifeleoji/Sentry',
        unchanged='author detector/router/prompts/verifier/updater/playbook/config; official benchmark tasks/resources/verifiers',
        adaptations=['Qwen3.5-35B-A3B replaces paper 9B', 'benchmark action format and reply/time budgets retained',
                     'auxiliary calls counted in shared costs/output budget', 'Claw intervention scope is manager-only'])
    write(plan_path, plan)
    return plan


def terminal(job, backend, limit):
    import fcntl
    from scripts import run_terminal_research_round335 as runner
    from power_agent import experiment_priority_round376 as priority
    folder = Path(job['sentry_playbook_path']).parent
    # A second coordinator must not race the serial playbook writer.
    with (folder / 'coordinator.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        source = RUN / 'terminal_source'
        if not (source / 'sentry_ready.json').exists():
            shutil.copytree(CONFIRM / 'terminal_source', source,
                ignore=shutil.ignore_patterns('__pycache__'), dirs_exist_ok=True)
            for name in ['sentry_paper_round400.py', 'tb21_sentry_paper_round400.py',
                         'tb21_cached_image_round396.py', 'agentbay_key_pool_round395.py']:
                shutil.copyfile(ROOT / 'power_agent' / name, source / 'power_agent' / name)
            author = source / 'third_party/paper_baselines_round400/Sentry'
            shutil.copytree(ROOT / 'third_party/paper_baselines_round400/Sentry/Sentry', author / 'Sentry',
                            ignore=shutil.ignore_patterns('__pycache__'), dirs_exist_ok=True)
            shutil.copytree(ROOT / 'third_party/paper_baselines_round400/Sentry/configs', author / 'configs', dirs_exist_ok=True)
            shutil.copyfile(ROOT / 'third_party/paper_baselines_round400/Sentry/LICENSE', author / 'LICENSE')
            entry = source / 'scripts/terminal_trial_entry_round335.py'
            text = entry.read_text().replace('from power_agent.publication_trace_round186 import',
                'from power_agent.agentbay_key_pool_round395 import install\ninstall()\nfrom power_agent.publication_trace_round186 import')
            entry.write_text(text)
            write(source / 'sentry_ready.json', dict(author_code_copied=True))
        job = dict(job, source_snapshot=str(source),
            agent_import_path='power_agent.tb21_sentry_paper_round400:SentryTerminalAgent',
            live_trial_limit=1, per_backend_live_trial_limit=1, attempt_limit=3)
        if limit:
            job['tasks'] = job['tasks'][:limit]
            job['id'] += '_diagnostic' + str(limit)
            folder = folder / ('diagnostic' + str(limit))
            job['sentry_playbook_path'] = str(folder / 'playbook.json')
        coverage = json.loads((ROOT / 'artifacts/tb_image_probe_round396.json').read_text())
        job['preloaded_image_tasks'] = coverage['coverage']['covered']
        original_build = runner.build_config

        def build(template, job, task, endpoint, name, folder):
            config = original_build(template, job, task, endpoint, name, folder)
            config['agent']['kwargs']['sentry_playbook_path'] = job['sentry_playbook_path']
            return config
        runner.build_config = build
        runner.ready_states = lambda: [backend]
        priority.defer = lambda *args, **kwargs: False
        env = dict(os.environ, RESEARCH_BACKGROUND_JOB='1', OMP_NUM_THREADS='1',
                   OPENBLAS_NUM_THREADS='1', TOKENIZERS_PARALLELISM='false')
        for key in list(env):
            if key.lower() in ('http_proxy', 'https_proxy', 'all_proxy'):
                env.pop(key)
        write(folder / 'job.json', job)
        print(json.dumps(runner.run_job(folder, job, env, {})), flush=True)


def gateway_benchmark(job, backend, limit):
    import fcntl
    from scripts import run_research_supplement_round326 as helper
    folder = Path(job['sentry_playbook_path']).parent
    if limit:
        folder = folder / ('diagnostic' + str(limit))
        job = dict(job, tasks=job['tasks'][:limit], sentry_playbook_path=str(folder / 'playbook.json'))
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / 'coordinator.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        job = dict(job, endpoint=backend)
        write(folder / 'job.json', job)
        helper.D = RUN
        helper.PORT = 19841 if job['benchmark'] == 'clawarena' else 19842
        for name in ['assets', 'skills_template.json']:
            target = RUN / name
            if not target.exists():
                target.symlink_to(CONFIRM / name, target_is_directory=(name == 'assets'))
        if job['benchmark'] == 'clawarena':
            shutil.copyfile(ROOT / 'artifacts/research_supplement_round326_20261021/jobs/01_clawarena_fixed_base_s111/inventory.json',
                            folder / 'inventory.json')
        env = helper.environment(folder)
        env.update(RESEARCH_VM_WORKERS='1', SKILLSBENCH_VM_PREPARATIONS='1',
                   OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', TOKENIZERS_PARALLELISM='false')
        with (folder / 'gateway.log').open('a') as log:
            gateway = subprocess.Popen([str(helper.PYTHON), str(ROOT / 'scripts/sentry_gateway_round400.py')],
                cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        try:
            for _ in range(120):
                if gateway.poll() is not None:
                    raise RuntimeError('Sentry gateway exited; inspect gateway.log')
                try:
                    response = helper.httpx.get(f'http://127.0.0.1:{helper.PORT}/health', trust_env=False, timeout=2)
                    if response.status_code == 200:
                        break
                except helper.httpx.ConnectError:
                    pass
                time.sleep(.5)
            else:
                raise RuntimeError('Sentry gateway startup timed out')
            write(folder / 'status.json', dict(phase='running', pid=os.getpid(), gateway_pid=gateway.pid))
            if job['benchmark'] == 'clawarena':
                # One scenario at a time; the author playbook persists in the
                # same gateway process between scenarios in the frozen order.
                for task in job['tasks']:
                    result = helper.claw_job(folder, dict(job, tasks=[task]), env, {})
                    if result['phase'] != 'finished':
                        raise RuntimeError('Scenario incomplete: ' + task)
                result = dict(phase='finished', completed_units=len(job['tasks']))
            else:
                # Start fresh VM workers. Reusing an active method batch here
                # would redirect its gateway while that experiment is running.
                previous = folder / 'fresh_worker_origin'
                (previous / 'private').mkdir(parents=True, exist_ok=True)
                write(previous / 'retry_controller_round315.json', dict(workers={}))
                result = helper.skills_job(folder, job, env, previous, {})
            write(folder / 'status.json', result)
            print(json.dumps(result), flush=True)
        finally:
            gateway.terminate()
            gateway.wait(timeout=30)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', choices=['terminalbench', 'skillsbench', 'clawarena'])
    parser.add_argument('--backend', default='http://127.0.0.1:18600')
    parser.add_argument('--limit', type=int, default=0, help='Separate diagnostic prefix; never reported as a full run')
    args = parser.parse_args()
    plan = prepare()
    if args.run:
        job = next(j for j in plan['jobs'] if j['benchmark'] == args.run)
        (terminal if args.run == 'terminalbench' else gateway_benchmark)(job, args.backend, args.limit)
    else:
        print(json.dumps(dict(plan=str(RUN / 'plan.json'),
            jobs=[dict(benchmark=j['benchmark'], tasks=len(j['tasks'])) for j in plan['jobs']])))
