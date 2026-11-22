"""Official public600 main/base evaluation; reuse a six-domain smoke test."""
import copy
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.queue_skills_tuning_round416 import environment, read, write
from scripts.shared_endpoint_actor_reservations import process_live
from scripts.process_admission_round457 import admission_allowed

RUN = ROOT / 'artifacts/automationbench_round439_20261031'
BENCH = Path('/cpfs01/pnx/co-harness/HarnessForge/external/automationbench-v1.0.6')
OFFICIAL_PY = '/cpfs01/pnx/miniconda3/bin/python3.13'
GATEWAY_PY = str(ROOT / 'artifacts/clawarena_team_env_round305/bin/python')
HOSTS = ['http://127.0.0.1:18600'] + [f'http://109.22.128.{r}:18600'
    for r in ['147', '168', '169', '153', '155', '140', '154']]


def official_env():
    env = environment()
    env.update(OPENAI_API_KEY='EMPTY', HF_HUB_OFFLINE='1', PYTHONPATH=':'.join([
        str(BENCH / '.venv/lib/python3.13/site-packages'), str(BENCH), str(ROOT)]))
    return env


def prepare():
    RUN.mkdir(exist_ok=True)
    if (RUN / 'registration.json').exists():
        return read(RUN / 'registration.json')
    if not (RUN / 'inventory.json').exists():
        subprocess.run([OFFICIAL_PY, str(ROOT / 'scripts/automationbench_inventory_round439.py'),
            str(RUN / 'inventory.json')], env=official_env(), check=True)
    inventory = read(RUN / 'inventory.json')
    names = [t['name'] for t in inventory['tasks']]
    smoke = [next(n for n in names if n.startswith(domain + '.')) for domain in inventory['domains']]
    from dataclasses import asdict
    from power_agent.progress_sampling_round355 import RECIPES
    arms = []
    for index, (name, policy) in enumerate([('base', 'fixed_base'), ('main', 'typed_adaptive_stall')]):
        folder = RUN / name
        folder.mkdir(exist_ok=True)
        job = dict(id='automationbench_' + name + '_s111', benchmark='skillsbench',
            evaluation_benchmark='automationbench', policy=policy, seed=111,
            tasks=names, shared_physical_slots=True)
        if name == 'main':
            job['progress_profile'] = asdict(RECIPES[policy])
        write(folder / 'job.json', job)
        arms.append(dict(name=name, policy=policy, folder=str(folder), port=29400 + index))
    registration = dict(at=time.time(), benchmark='AutomationBench public v1.0.6',
        model='Qwen/Qwen3.5-35B-A3B', domains=inventory['domains'], tasks=names,
        smoke=smoke, arms=arms, task_concurrency_per_arm=24,
        max_model_tokens_per_response=65536, max_steps=50, toolset='api', seed=111,
        main='Frozen typed_adaptive_stall; public tool feedback only; no tuning on AutomationBench scores.',
        scoring='Official partial_credit and task_completed_correctly; simple domain excluded.',
        reuse='Smoke results retained; no reuse of old Qwen3.6 scores; first complete outcome including zero.',
        physical_cap_per_host=12, hosts=HOSTS)
    write(RUN / 'registration.json', registration)
    return registration


def launch_gateway(arm):
    folder = Path(arm['folder'])
    registration = read(RUN / 'registration.json')
    hosts = arm.get('backends', HOSTS)
    env = environment()
    env.update(RESEARCH_JOB_FILE=str(folder / 'job.json'), RESEARCH_RUN_DIR=str(folder),
        RESEARCH_GATEWAY_PORT=str(arm['port']), QWEN36_PRIMARY_BACKEND=hosts[0],
        QWEN36_BACKENDS=','.join(hosts), SKILLSBENCH_CONCURRENCY_PER_ARM='24',
        SKILLSBENCH_CONCURRENCY_PER_BACKEND='12',
        AUTOMATION439_INVENTORY=str(RUN / 'inventory.json'))
    # Existing gateway environment helper uses its established destination var.
    from scripts.run_research_supplement_round326 import environment as helper_environment
    env.update(helper_environment(folder))
    for k in list(env):
        if k.lower() in ['http_proxy', 'https_proxy', 'all_proxy']:
            env.pop(k)
    env.update(RESEARCH_JOB_FILE=str(folder / 'job.json'),
        RESEARCH_GATEWAY_PORT=str(arm['port']), SKILLSBENCH_CONCURRENCY_PER_BACKEND='12',
        SKILLSBENCH_CONCURRENCY_PER_ARM=str(registration.get('task_concurrency_per_arm', 24)),
        AUTOMATION_ELASTIC_POOL_ROUND441='1')
    with (folder / 'gateway.log').open('a') as log:
        process = subprocess.Popen([GATEWAY_PY, '-u', str(ROOT / 'scripts/automationbench_gateway_round439.py')],
            cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
    return process


def run():
    registration = prepare()
    with (RUN / 'queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = read(RUN / 'status.json')
        gateways = state.get('gateways', {})
        children = {}
        import httpx
        for arm in registration['arms']:
            if arm.get('paused'):
                continue
            if not process_live(gateways.get(arm['name'])):
                child = launch_gateway(arm)
                children['gateway:'+arm['name']] = child
                gateways[arm['name']] = child.pid
        with httpx.Client(trust_env=False, timeout=3) as client:
            for arm in registration['arms']:
                if arm.get('paused'):
                    continue
                for _ in range(120):
                    if not process_live(gateways[arm['name']]):
                        raise RuntimeError('Gateway failed; inspect ' + arm['folder'] + '/gateway.log')
                    try:
                        if client.get(f'http://127.0.0.1:{arm["port"]}/health').status_code == 200:
                            break
                    except httpx.HTTPError:
                        pass
                    time.sleep(1)
                else:
                    raise RuntimeError('Gateway readiness timeout')
        active = state.get('active', {})
        launched = state.get('launched', {})
        while True:
            for name, child in list(children.items()):
                if child.poll() is not None:
                    children.pop(name)
            registration = read(RUN / 'registration.json')
            results = []
            attention = []
            for arm in registration['arms']:
                name, folder = arm['name'], Path(arm['folder'])
                selected = {}
                outputs = sorted(p for p in folder.glob('smoke*.json')
                    if not p.name.endswith('.progress.json')) + sorted(p for p in folder.glob('full*.json')
                    if not p.name.endswith('.progress.json'))
                for output in outputs:
                    if output.exists():
                        try:
                            data = read(output)
                        except json.JSONDecodeError:
                            continue  # Official exporter is still writing this file.
                        aborted = set(data.get('meta', {}).get('aborted_tasks', []))
                        for task in data.get('tasks', []):
                            if task['name'] not in aborted and not task.get('errors'):
                                selected.setdefault(task['name'], task)
                for journal in sorted(folder.glob('*.completed.jsonl')):
                    if not journal.exists():
                        continue
                    for line in journal.read_text().splitlines(keepends=True):
                        if not line.endswith('\n') or not line.strip():
                            continue
                        raw = json.loads(line)
                        info = raw.get('info') or {}
                        if isinstance(info, str):
                            info = json.loads(info)
                        messages = (raw.get('prompt') or []) + (raw.get('completion') or [])
                        steps = sum(m.get('role') == 'assistant' for m in raw.get('completion', []))
                        aborted = bool(messages and messages[-1].get('role') == 'assistant'
                            and messages[-1].get('tool_calls') and steps < 48)
                        errors = (raw.get('_debug') or {}).get('errors', [])
                        if aborted or errors:
                            continue
                        name_in_journal = info['task_name']
                        selected.setdefault(name_in_journal, dict(name=name_in_journal,
                            score=float(raw['reward']), passed=raw['reward'] == 1.,
                            source=str(journal), steps=steps))
                task_list = arm.get('tasks', registration['tasks'])
                smoke_tasks = arm.get('smoke_tasks', registration['smoke'])
                merged = dict(policy=arm['policy'], valid=len(selected), planned=len(task_list),
                    passed=sum(bool(t.get('passed')) for t in selected.values()), tasks=list(selected.values()))
                write(folder / 'selected_results.json', merged)
                if arm.get('paused'):
                    results.append(dict(arm=name, phase='paused', valid=len(selected)))
                    continue
                if not process_live(gateways.get(name)):
                    gateways[name] = launch_gateway(arm).pid
                    with httpx.Client(trust_env=False, timeout=3) as client:
                        for _ in range(120):
                            if not process_live(gateways[name]):
                                raise RuntimeError('Gateway failed: ' + name)
                            try:
                                if client.get(f'http://127.0.0.1:{arm["port"]}/health').status_code == 200:
                                    break
                            except httpx.HTTPError:
                                pass
                            time.sleep(.5)
                        else:
                            raise RuntimeError('Gateway readiness timeout: ' + name)
                if process_live(active.get(name)):
                    observed = set(selected)
                    for progress in folder.glob('*.progress.json'):
                        if progress.exists():
                            observed.update(t['name'] for t in read(progress).get('tasks', []))
                    results.append(dict(arm=name, phase='running', valid=len(selected),
                                        scored_observed=len(observed)))
                    continue
                active.pop(name, None)
                smoke_done = (folder / 'smoke.json').exists()
                phase = 'full' if smoke_done else 'smoke'
                missing_smoke = [t for t in smoke_tasks if t not in selected]
                retry_smoke = bool(arm.get('pilot_family') and missing_smoke
                    and (smoke_done or launched.get(name + ':smoke')))
                if retry_smoke:
                    retries = sum(tag.startswith(name + ':smoke-retry') for tag in launched)
                    if retries >= 2:
                        attention.append(name + ':pilot_infrastructure_retries_exhausted')
                        continue
                    phase = 'smoke-retry' + str(retries + 1)
                elif smoke_done and missing_smoke:
                    attention.append(name + ':smoke_incomplete_or_provider_error')
                    continue
                if not missing_smoke and arm.get('pilot_family'):
                    smoke_done = True
                    phase = 'full'
                if smoke_done and not missing_smoke and arm.get('pilot_gate') == 'pending':
                    results.append(dict(arm=name, phase='awaiting_paired_pilot_gate', valid=len(selected)))
                    continue
                pending = missing_smoke if retry_smoke else [t for t in task_list if t not in selected] if smoke_done else smoke_tasks
                if not pending:
                    results.append(dict(arm=name, phase='finished', valid=len(selected)))
                    continue
                tag = name + ':' + phase
                generation = arm.get('full_launch_generation', registration.get('full_launch_generation', 0)) if phase == 'full' else 0
                if generation:
                    tag += ':' + str(generation)
                if launched.get(tag):
                    attention.append(tag + ':inspect_incomplete_run')
                    continue
                if not admission_allowed():
                    continue
                command = [OFFICIAL_PY, '-u', str(ROOT / 'scripts/run_automationbench_round439.py'),
                    '--model', registration['model'], '--base-url',
                    f'http://127.0.0.1:{arm["port"]}/thought05/automationbench/v1',
                    '--api-key', 'EMPTY', '--toolset', 'api', '--domains', 'all',
                    '--tasks', ','.join(pending), '--max-steps', '50',
                    '--max-concurrent', str(arm.get('pilot_concurrency', 6)) if phase.startswith('smoke') else str(registration.get('task_concurrency_per_arm', 24)),
                    '--save-every', '1', '--export-json', str(folder / (phase + (f'-g{generation}' if generation else '') + '.json'))]
                with (folder / (phase + (f'-g{generation}' if generation else '') + '.log')).open('a') as log:
                    child = subprocess.Popen(command, cwd=ROOT, env=official_env(),
                        stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
                active[name] = child.pid
                children[name] = child
                launched[tag] = dict(at=time.time(), pid=child.pid, tasks=len(pending))
                results.append(dict(arm=name, phase=phase, valid=len(selected)))
            enabled = [x for x in results if x['phase'] != 'paused']
            finished = len(results) == len(registration['arms']) and bool(enabled) and all(x['phase'] == 'finished' for x in enabled)
            write(RUN / 'status.json', dict(at=time.time(), pid=os.getpid(),
                gateways=gateways, active=active, launched=launched,
                arms=results, needs_attention=attention,
                phase='finished' if finished else 'running'))
            if finished:
                return
            time.sleep(20)


if __name__ == '__main__':
    run()
