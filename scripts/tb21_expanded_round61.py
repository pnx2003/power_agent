"""Frozen real-TB2.1 screen, automatic expansion, and paired accounting."""
import argparse
import asyncio
from collections import Counter
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time
import tomllib

ROOT = Path('/cpfs01/pnx/power_agent')
TAG = 'round61_20261013'
SOURCE = ROOT / 'artifacts' / ('tb21_expanded_source_' + TAG)
MANIFEST = ROOT / 'artifacts' / ('tb21_expanded_manifest_' + TAG + '.json')
STATE = ROOT / 'artifacts' / ('tb21_expanded_queue_' + TAG + '.json')
ANALYSIS = ROOT / 'artifacts' / ('tb21_expanded_analysis_' + TAG + '.json')
PYTHON = '/cpfs01/pnx/miniconda3/envs/tb2.1/bin/python'
TASKS = Path('/cpfs01/pnx/terminal-bench-2-1/tasks')
SEED = 2026106101
ARMS = ('base', 'direct', 'memory', 'prefill', 'mh128', 'mh512', 'conditional')
ENDPOINTS = ['http://109.22.128.145:18600/v1', 'http://109.22.128.152:18600/v1']


def stamp():
    return datetime.now(timezone.utc).isoformat()


def write(path, data):
    path = Path(path)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str) + '\n')
    temp.replace(path)


def prepare():
    if MANIFEST.exists():
        return json.loads(MANIFEST.read_text())
    all_tasks = sorted(p.parent.name for p in TASKS.glob('*/task.toml'))
    screen = random.Random(SEED).sample(all_tasks, 24)
    historical = json.loads((ROOT / 'artifacts/v78_original_time_base_guide_pass2_20261007.json').read_text())
    template = json.loads((Path(historical['task_results'][0]['base'][0]['result']).parent / 'config.json').read_text())
    SOURCE.mkdir()
    shutil.copytree(ROOT / 'power_agent', SOURCE / 'power_agent', ignore=shutil.ignore_patterns('__pycache__'))
    (SOURCE / 'scripts').mkdir()
    shutil.copyfile(Path(__file__), SOURCE / 'scripts' / Path(__file__).name)
    memory = SOURCE / 'compiled_training_experience.json'
    shutil.copyfile(ROOT / 'artifacts/v79_sampling_source_20261007/compiled_training_experience.json', memory)
    config_dir = ROOT / 'artifacts' / ('tb21_expanded_configs_' + TAG)
    config_dir.mkdir()
    trials_dir = ROOT / 'artifacts' / ('tb21_expanded_trials_' + TAG)
    rows = []
    for index, task in enumerate(screen):
        public = SOURCE / 'task_public_inputs' / task
        public.mkdir(parents=True)
        for name in ('instruction.md', 'task.toml'):
            shutil.copyfile(TASKS / task / name, public / name)
        specs = tomllib.loads((TASKS / task / 'task.toml').read_text())
        for arm in ARMS:
            name = f'tb21-{arm}-{task}-seed{SEED}-{TAG}'
            config = json.loads(json.dumps(template))
            config.pop('job_id', None)
            config.update(task=dict(path=str(TASKS / task)), trial_name=name, trials_dir=str(trials_dir))
            agent = config['agent']
            agent.update(name='tb21-local-sampling-round61',
                         import_path='power_agent.tb21_local_sampling_round61:TB21LocalSamplingAgent',
                         override_timeout_sec=None, concurrency_group=name)
            kw = agent['kwargs']
            kw.update(experiment_arm=arm, api_base=ENDPOINTS[index % len(ENDPOINTS)],
                      experience_index_path=str(memory), sampling_seed=SEED,
                      total_token_limit=16384, max_turns=128, block_size=4096,
                      mcmc_steps=1, sampling_budget_sec=specs['agent']['timeout_sec'],
                      sampling_boundary_reserve_sec=min(90, specs['agent']['timeout_sec'] / 10),
                      public_review_limit=0, fixed_alpha=1.0, experience_beta=1.0,
                      exact_stop_search_on_terminal=True)
            kw['llm_kwargs'].update(max_tokens=16384)
            path = config_dir / (name + '.json')
            write(path, config)
            rows.append(dict(name=name, task=task, arm=arm, seed=SEED,
                             endpoint=kw['api_base'], configuration=str(path),
                             outcome=str(trials_dir / name / 'outcome.json'),
                             stage='screen_first12' if index < 12 else 'screen_next12',
                             pool='validation', phase='registered'))
    registration = dict(created_at=stamp(), phase='registered_before_any_new_actor',
        original_real_TB21_task_count=len(all_tasks), all_tasks=all_tasks,
        screen_tasks=screen, public_task_selection_seed=SEED,
        task_selection_uses_rewards=False, historical_scores_not_matched_budget=False,
        arms=ARMS, rows=rows, source_snapshot=str(SOURCE), frozen_memory=str(memory),
        endpoints=ENDPOINTS, third_endpoint_pending_user=True,
        output_cap_all_requests=16384, original_task_timeouts=True,
        original_verifier_and_resource_settings=True,
        max_per_endpoint=dict(full=4, validation=4, combined=8),
        promotion='After fixed first12 paired complete: positive net gain over base and nonnegative net gain over DIRECT, all involved output charges known. Promote at most2 by aggregate success then cost then registered arm order. Exploratory gate, no significance claim.',
        full_suite='Complete89paired base+promoted methods, reuse exactly same source/seed/task/arm pilot cells; new89 confirmationseed2026106102 once full development score positive.',
        primary='All fixed task denominator, infrastructure/unknown outcomes retained as non-success in conservative observed score; report unknown separately.',
        screening_is_development=True, new_trials_are_not_untouched89_holdout=True,
        hidden_verifier_used_online=False, Fable_calls=0,
        method_scope='Local stopping-prefix MH, not whole-trajectory power or verified experience transport.')
    write(MANIFEST, registration)
    return registration


async def trial(name):
    os.environ['LITELLM_LOCAL_MODEL_COST_MAP'] = 'True'
    sys.path[:0] = [str(SOURCE), str(ROOT), '/cpfs01/pnx/terminal-bench-2-1']
    from dotenv import load_dotenv
    load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env')
    for key in ('http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY', 'all_proxy'):
        os.environ.pop(key, None)
    from loguru import logger
    logger.remove()
    logger.disable('agentbay')
    from harbor.models.trial.config import TrialConfig
    from harbor.trial.trial import Trial
    from power_agent.tb21_local_sampling_round61 import TB21LocalSamplingAgent
    from scripts.shared_endpoint_actor_reservations import acquire, release
    manifest = json.loads(MANIFEST.read_text())
    row = next(r for r in manifest['rows'] if r['name'] == name)
    config = TrialConfig.model_validate_json(Path(row['configuration']).read_text())
    directory = Path(config.trials_dir) / name
    if directory.exists():
        raise RuntimeError('Preserve already attempted trial')
    public = SOURCE / 'task_public_inputs' / row['task']
    for filename in ('instruction.md', 'task.toml'):
        if (public / filename).read_bytes() != (TASKS / row['task'] / filename).read_bytes():
            raise RuntimeError('Public task settings changed after registration')
    claim = None
    while claim is None:
        claim = acquire(row['endpoint'], 1, name, 'tb21-round61-' + row['pool'])
        if claim is None:
            await asyncio.sleep(5)
    stats = dict(requests=0, responses=0, known_output_tokens=0, known_input_tokens=0,
                 valid_output_responses=0)
    outcome = dict(name=name, task=row['task'], arm=row['arm'], seed=row['seed'],
                   phase='admitted', started_at=stamp(), source=str(SOURCE))
    native = None
    started = time.monotonic()
    class BilledLLM(TB21LocalSamplingAgent.LLM_CLASS):
        def __init__(self, **kw):
            super().__init__(**kw)
            async def request(req):
                stats['requests'] += 1
                req.extensions['tb61_serial'] = stats['requests']
            async def response(resp):
                await resp.aread()
                stats['responses'] += 1
                try:
                    data = resp.json()
                    if isinstance(data, list) and len(data) == 1:
                        data = data[0]
                    usage = data.get('meta_info') or data.get('usage') or {}
                except (ValueError, AttributeError):
                    usage = {}
                output = usage.get('completion_tokens')
                if type(output) is int and output >= 0:
                    stats['known_output_tokens'] += output
                    stats['valid_output_responses'] += 1
                inputs = usage.get('prompt_tokens')
                if type(inputs) is int and inputs >= 0:
                    stats['known_input_tokens'] += inputs
                with (directory / 'physical-rpc.jsonl').open('a') as stream:
                    stream.write(json.dumps(dict(serial=resp.request.extensions.get('tb61_serial'),
                        path=resp.request.url.path, status=resp.status_code, usage=usage)) + '\n')
            self._client.event_hooks.setdefault('request', []).append(request)
            self._client.event_hooks.setdefault('response', []).append(response)
    TB21LocalSamplingAgent.LLM_CLASS = BilledLLM
    try:
        native = await Trial.create(config)
        write(directory / 'outcome.json', outcome)
        await native.run()
    except BaseException as error:
        outcome['driver_exception'] = dict(type=type(error).__name__, message=str(error)[:1500])
    finally:
        if native is not None:
            result = native.result
            actor = native.agent
            reward = result.verifier_result.rewards.get('reward') if result.verifier_result else None
            log = directory / 'trial.log'
            cleaned = log.is_file() and '[agentbay] session deleted' in log.read_text(errors='replace')
            complete = stats['requests'] == stats['responses'] == stats['valid_output_responses']
            charged = actor.returned_budget.used
            outcome.update(raw_reward=reward, observed_success=1 if reward == 1 else 0,
                original_exception=result.exception_info.model_dump(mode='json') if result.exception_info else None,
                cleanup_complete=cleaned, physical_RPC=stats, output_charge=charged,
                output_charge_verified=complete and charged == stats['known_output_tokens'],
                actor_metadata=result.agent_result.model_dump(mode='json') if result.agent_result else None,
                original_official_verifier=True, verifier_stdout_present=(directory / 'verifier/test-stdout.txt').is_file())
            if cleaned:
                release(claim['token'], 'original_task_terminal_and_cleaned')
        else:
            release(claim['token'], 'trial_creation_failed_before_actor')
            directory.mkdir(parents=True, exist_ok=True)
            outcome.update(observed_success=0, cleanup_complete=False, output_charge_verified=False)
        outcome.update(phase='terminal', finished_at=stamp(), seconds=time.monotonic()-started)
        write(directory / 'outcome.json', outcome)


def paired(manifest, methods, tasks, seed):
    outcomes = {}
    for row in manifest['rows']:
        if row['seed'] != seed or row['task'] not in tasks:
            continue
        path = Path(row['outcome'])
        if path.exists():
            record = json.loads(path.read_text())
            if record.get('phase') == 'terminal':
                outcomes[row['task'], row['arm']] = record
    answer = {}
    for method in methods:
        pairs = [(outcomes[t, method], outcomes[t, 'base']) for t in tasks
                 if (t, method) in outcomes and (t, 'base') in outcomes]
        wins = sum(a['observed_success'] > b['observed_success'] for a, b in pairs)
        losses = sum(a['observed_success'] < b['observed_success'] for a, b in pairs)
        discordant = wins + losses
        p = min(1.0, 2 * sum(math.comb(discordant, k) for k in range(min(wins, losses)+1)) / 2**discordant) if discordant else 1.0
        answer[method] = dict(pairs=len(pairs), registered=len(tasks),
            successes=sum(a['observed_success'] for a, _ in pairs),
            base_successes=sum(b['observed_success'] for _, b in pairs), wins=wins, losses=losses,
            exact_discordance_p=p, known_output_tokens=sum(a.get('physical_RPC', {}).get('known_output_tokens', 0) for a, _ in pairs),
            all_charge_verified=len(pairs) == len(tasks) and all(a.get('output_charge_verified') and b.get('output_charge_verified') for a,b in pairs),
            unknown_rewards=sum(a.get('raw_reward') is None or b.get('raw_reward') is None for a,b in pairs))
    return answer


def schedule():
    if STATE.exists():
        raise RuntimeError('Existing controller state must be preserved')
    manifest = json.loads(MANIFEST.read_text())
    rows = manifest['rows']
    # The full-suite base does not depend on selecting a winning method. Start
    # its remaining65 tasks in the reserved full pool alongside the screen.
    add_full_rows(manifest, rows, [], SEED, 'full89')
    random.Random(SEED + 1).shuffle(rows)
    qualification = next(r for r in rows if r['arm']=='mh128' and r['task']=='openssl-selfsigned-cert')
    state = dict(pid=os.getpid(), phase='native_task_qualification', started_at=stamp(), rows=rows,
                 qualification=qualification['name'], qualification_reward_not_a_gate=True)
    children = []
    promoted = None
    qualified = False
    while True:
        for process, row in children:
            if process.poll() is not None:
                row.update(phase='driver_terminal', exit_code=process.returncode)
        active = Counter((r['endpoint'], r['pool']) for p,r in children if p.poll() is None)
        # The first12 are completed across ALL arms before selecting a method.
        allowed = ('screen_first12', 'full89') if promoted is None else ('screen_first12', 'screen_next12', 'full89', 'confirmation89')
        for row in rows:
            if row['phase'] != 'registered' or row['stage'] not in allowed:
                continue
            if not qualified and row is not qualification:
                continue
            key = (row['endpoint'], row['pool'])
            if active[key] >= 4:
                continue
            log = ROOT / 'logs' / (row['name'] + '.log')
            with log.open('x') as stream:
                process = subprocess.Popen([PYTHON, str(SOURCE / 'scripts' / Path(__file__).name), '--trial', row['name']],
                    cwd=SOURCE, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                    start_new_session=True)
            row.update(phase='driver_started', pid=process.pid, log=str(log))
            children.append((process,row))
            active[key] += 1
        manifest['rows'] = rows
        write(MANIFEST, manifest)
        write(STATE, state)
        if not qualified and qualification['phase']=='driver_terminal':
            path=Path(qualification['outcome'])
            proof=json.loads(path.read_text()) if path.exists() else {}
            qualified=(proof.get('phase')=='terminal' and proof.get('cleanup_complete') is True
                       and proof.get('output_charge_verified') is True
                       and proof.get('verifier_stdout_present') is True
                       and proof.get('raw_reward') in (0,1))
            state['qualification_operational_passed']=qualified
            if not qualified:
                state['phase']='qualification_failed_preserve_remaining'
                write(STATE,state)
                return
            state['phase']='full_base89_and_fixed_first12_running'
        analyses = dict(at=stamp(), screen_first12=paired(manifest, ARMS[1:], manifest['screen_tasks'][:12], SEED),
                        screen24=paired(manifest, ARMS[1:], manifest['screen_tasks'], SEED))
        write(ANALYSIS, analyses)
        first = [r for r in rows if r['stage'] == 'screen_first12']
        if promoted is None and all(r['phase'] == 'driver_terminal' for r in first):
            scores = analyses['screen_first12']
            direct_success = scores['direct']['successes']
            eligible = [a for a in ARMS[1:] if scores[a]['all_charge_verified']
                        and scores[a]['wins'] > scores[a]['losses'] and scores[a]['successes'] >= direct_success]
            promoted = sorted(eligible, key=lambda a: (-scores[a]['successes'], scores[a]['known_output_tokens'], ARMS.index(a)))[:2]
            state.update(promoted=promoted, phase='full_and_validation_running' if promoted else 'remaining_validation_running')
            if promoted:
                add_full_rows(manifest, rows, promoted, SEED, 'full89')
        if promoted is not None:
            analyses['full89'] = paired(manifest, promoted, manifest['all_tasks'], SEED)
            write(ANALYSIS, analyses)
            if promoted and not state.get('confirmation_registered') and all(
                    r['phase'] == 'driver_terminal' for r in rows if r['stage'] == 'full89'):
                winners = [a for a in promoted if analyses['full89'][a]['all_charge_verified']
                           and analyses['full89'][a]['wins'] > analyses['full89'][a]['losses']]
                if winners:
                    add_full_rows(manifest, rows, winners, SEED + 1, 'confirmation89')
                    state['confirmation_registered'] = winners
                    state['phase'] = 'independent_confirmation_running'
            analyses['confirmation89'] = paired(manifest, state.get('confirmation_registered', []), manifest['all_tasks'], SEED + 1)
            write(ANALYSIS, analyses)
        if all(r['phase'] == 'driver_terminal' for r in rows):
            state.update(phase='terminal', finished_at=stamp())
            write(STATE, state)
            return
        time.sleep(15)


def add_full_rows(manifest, rows, methods, seed, stage):
    templates = {r['arm']: r for r in rows if r['seed'] == SEED}
    for index, task in enumerate(manifest['all_tasks']):
        public = SOURCE / 'task_public_inputs' / task
        if not public.exists():
            public.mkdir(parents=True)
            for filename in ('instruction.md', 'task.toml'):
                shutil.copyfile(TASKS / task / filename, public / filename)
        specs = tomllib.loads((TASKS / task / 'task.toml').read_text())
        for arm in ('base', *methods):
            if any(r['task']==task and r['arm']==arm and r['seed']==seed for r in rows):
                continue
            template = templates[arm]
            config = json.loads(Path(template['configuration']).read_text())
            name = f'tb21-{arm}-{task}-seed{seed}-{TAG}'
            config.update(task=dict(path=str(TASKS / task)), trial_name=name)
            config['agent']['concurrency_group'] = name
            kw = config['agent']['kwargs']
            kw.update(sampling_seed=seed, api_base=manifest['endpoints'][index % len(manifest['endpoints'])],
                      sampling_budget_sec=specs['agent']['timeout_sec'],
                      sampling_boundary_reserve_sec=min(90, specs['agent']['timeout_sec']/10))
            path = Path(template['configuration']).parent / (name + '.json')
            write(path,config)
            rows.append(dict(name=name, task=task, arm=arm, seed=seed, endpoint=kw['api_base'],
                configuration=str(path), outcome=str(Path(config['trials_dir']) / name / 'outcome.json'),
                stage=stage, pool='full', phase='registered'))
    manifest['rows'] = rows
    write(MANIFEST, manifest)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--schedule', action='store_true')
    parser.add_argument('--trial')
    args = parser.parse_args()
    if args.prepare:
        m=prepare()
        print(json.dumps(dict(registered=len(m['rows']), screen_tasks=m['screen_tasks'], source=str(SOURCE))))
    elif args.schedule:
        schedule()
    elif args.trial:
        asyncio.run(trial(args.trial))
