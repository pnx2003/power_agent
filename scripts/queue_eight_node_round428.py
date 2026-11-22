"""Eight-host completion-first campaign with mixed workloads and a seed gate."""
import argparse
import copy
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
from concurrent.futures import ThreadPoolExecutor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import queue_main_ablation_round404 as old
from scripts import queue_skills_tuning_round416 as tuning
from scripts import queue_post_exploration_round417 as diagnostics
from power_agent.skills_adaptation_round428 import MAIN, MODES, POLICIES, install
from scripts.process_admission_round457 import admission_allowed

RUN = ROOT / 'artifacts/eight_node_round428_20261030'
NEW = ['153', '155', '140', '154']
HOSTS = dict(local='http://127.0.0.1:18600', **{
    role: 'http://109.22.128.' + role + ':18600' for role in ['147', '168', '169', *NEW]})
KEYS = ['9a2e2d', '94825e', 'f16e72', '600b0c', '580916', '798cc7']


def count(job):
    folder = Path(job['folder'])
    if job['kind'] == 'historical_base433':
        tasks = set(tuning.read(Path(job['campaign']) / 'plan.json')['tasks']['skillsbench'])
        base = tuning.read(ROOT / 'artifacts/skillsbench_official_round312_20261019/manifest.json')
        completed = {r['task'] for r in base['rows'] if r['arm'] == 'base' and r.get('valid')}
        completed.update(r['task'] for r in tuning.read(folder / 'manifest.json').get('rows', []) if r.get('valid'))
        return len(tasks & completed)
    if job['kind'] == 'coverage':
        value = tuning.read(Path(job['coverage_file']))
        if job.get('profile'):
            return next((r['valid'] for r in value.get('profiles', []) if r['profile'] == job['profile']), 0)
        return value.get('valid', 0)
    if job['benchmark'] == 'skillsbench':
        return sum(bool(r.get('valid')) for r in tuning.read(folder / 'manifest.json').get('rows', []))
    if job['benchmark'] == 'terminalbench':
        return tuning.read(folder / 'terminal_scores.json').get('valid', 0)
    result = tuning.read(folder / 'terminal.json')
    if job['kind'] == 'paper':
        result = tuning.read(folder / 'status.json')
    return result.get('completed_units', 0) if result.get('phase') == 'finished' else 0


def busy(job):
    folder = Path(job['folder'])
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / 'coordinator.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return False
        except BlockingIOError:
            return True


def prepare():
    RUN.mkdir(parents=True, exist_ok=True)
    with (RUN / 'prepare.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (RUN / 'registration.json').exists():
            return extend_catalog(tuning.read(RUN / 'registration.json'))
        from power_agent import progress_sampling_round355 as sampling
        install(sampling)
        source = RUN / 'source'
        for kind in ['gateway_source', 'terminal_source']:
            shutil.copytree(diagnostics.RUN / 'source' / kind, source / kind,
                            symlinks=True, ignore=shutil.ignore_patterns('__pycache__'), dirs_exist_ok=True)
            package = source / kind / 'power_agent'
            shutil.copyfile(ROOT / 'power_agent/skills_adaptation_round428.py', package / 'skills_adaptation_round428.py')
            module = package / 'progress_sampling_round355.py'
            with module.open('a') as stream:
                stream.write('\nimport sys as _sys428\n'
                    'from power_agent.skills_adaptation_round428 import install as _install428\n'
                    '_install428(_sys428.modules[__name__])\n')
            registry = source / kind / 'scripts/shared_endpoint_actor_reservations.py'
            text = registry.read_text()
            start = text.index('CAP_CONFIG='); end = text.index('\n', start)
            registry.write_text(text[:start] + f'CAP_CONFIG=Path({str(RUN / "endpoint_capacity.json")!r})' + text[end:])
        template = tuning.read(tuning.REFERENCE / 'plan.json')
        tasks = template['tasks']['skillsbench']
        skill_templates = tuning.read(tuning.REFERENCE / 'skills_template.json')
        campaign = RUN / 'skills_adaptation'
        campaign.mkdir(exist_ok=True)
        for name in ['gateway_source', 'terminal_source']:
            (campaign / name).symlink_to(source / name)
        for name in ['assets', 'inventory.json', 'environment_overrides_round390']:
            (campaign / name).symlink_to(tuning.REFERENCE / name)
        tuning.write(campaign / 'plan.json', dict(template, tasks=dict(template['tasks'], skillsbench=tasks),
            method=MAIN, controls=list(POLICIES[1:]), default_seed=333, automatic_replication=False))
        tuning.write(campaign / 'skills_template.json', skill_templates)
        jobs = []
        for index, policy in enumerate(POLICIES):
            folder = campaign / 'jobs' / f'skillsbench_{policy}_s333'
            jobs.append(dict(id=folder.name, benchmark='skillsbench', policy=policy, seed=333,
                folder=str(folder), campaign=str(campaign), tasks=81, kind='adaptation',
                role=NEW[index % 4], workers=8, required=True, tier=0))
        # Reuse the identical recipe and nominal seed, with provenance. Old
        # subset-derived native seeds are not matched to the full-task controls.
        # No scores are selected, and no live source manifest is modified.
        from power_agent.skills_tuning_round416 import install as install_tuning
        install_tuning(sampling)
        original = asdict(sampling.RECIPES['skills_anchor060_zero416'])
        selected = asdict(sampling.RECIPES[MAIN])
        assert all(selected[k] == v for k, v in original.items())
        imported = []
        for block in tuning.prepare()['roles']['168']['blocks'][:2]:
            path = tuning.RUN / '168' / block['name'] / 'jobs/skillsbench_skills_anchor060_zero416_s333/manifest.json'
            for row in tuning.read(path).get('rows', []):
                if row.get('valid'):
                    imported.append(dict(copy.deepcopy(row), imported_from=str(path), imported_policy='skills_anchor060_zero416'))
        assert len({r['task'] for r in imported}) == len(imported)
        main_folder = Path(jobs[0]['folder'])
        initialize_import(main_folder, campaign, imported, skill_templates)
        # Complete the T.8 diagnostic table as well; its numbers stay separate.
        for role, lane in diagnostics.prepare()['roles'].items():
            for job in lane['new_skills']:
                folder = Path(job['campaign']) / 'jobs' / f'skillsbench_{job["policy"]}_s333'
                jobs.append(dict(job, folder=str(folder), kind='diagnostic417',
                    role=NEW[len(jobs) % 4], workers=6, required=True, tier=1))
        # Original component study, plus the original base completion.
        for job in old.prepare()['jobs']:
            if job['priority'] not in ['ablation', 'completion']:
                continue
            jobs.append(dict(job, folder=str(old.folder(job)), kind='registered', original=job,
                role=NEW[len(jobs) % 4], workers=4 if job['benchmark'] == 'terminalbench' else 2,
                required=True, tier=0))
        # Existing primary/control coverage is included in the global gate.
        for role, policies in [('local', ['ablate_error_types', 'fixed_explore', 'typed_adaptive_stall', 'fixed_t080_p050']),
                               ('remote', ['typed_no_loop', 'ablate_adaptive_strength', 'ablate_precision_action'])]:
            for policy in policies:
                base = ROOT / 'artifacts/skills_resume_round389_20261027' / role
                jobs.append(dict(id='historical_' + policy, benchmark='skillsbench', policy=policy, seed=111,
                    campaign=str(base), folder=str(base / 'jobs' / f'skillsbench_{policy}_s111'), tasks=81,
                    kind='historical', role=NEW[len(jobs) % 4], workers=4, required=True, tier=0))
        # Replications are predeclared now but cannot start before full coverage.
        for seed in [444, 555]:
            for policy in [MAIN, 'fixed_base', 'fixed_explore', 'skills_adapt_static_anchor428']:
                folder = campaign / 'jobs' / f'skillsbench_{policy}_s{seed}'
                jobs.append(dict(id=folder.name, benchmark='skillsbench', policy=policy, seed=seed,
                    campaign=str(campaign), folder=str(folder), tasks=81, kind='adaptation',
                    role=NEW[len(jobs) % 4], workers=8, required=False, tier=3))
        for job in old.prepare()['jobs']:
            if job['priority'] == 'multiseed':
                jobs.append(dict(job, folder=str(old.folder(job)), kind='registered', original=job,
                    role=NEW[len(jobs) % 4], workers=6 if job['benchmark'] == 'terminalbench' else 3,
                    required=False, tier=2))
        for index, job in enumerate(jobs):
            job['port'] = 26200 + index
        registration = dict(at=time.time(), start=time.time(), target_hours=[15, 20],
            new_seed_admission_hours=15, essential_admission_hours=20, hosts=HOSTS, key_ids=KEYS,
            key_soft_cap=64, physical_request_cap=12, max_parallel_skills_groups_per_new_host=3,
            max_parallel_other_groups_per_new_host=2, jobs=jobs, imported_main_valid=len(imported),
            profiles={p: asdict(sampling.RECIPES[p]) for p in POLICIES if p in sampling.RECIPES},
            selection='T.6/p0/window2 selected from the existing fixed24-task development comparison. '
                      'Full seed333 results are exploratory; fresh seeds wait for all main/base/ablations.',
            ordering='Full main/base/static/high-exploration and all ablations, then matched extra seeds. '
                     'Already running seed jobs drain; no live trial is interrupted.',
            budget='Launch essential jobs within20h; new seed cohorts only before15h and if estimated to fit20h. '
                   'Official tasks already started drain under their original budgets; time target is not a completion guarantee.')
        tuning.write(RUN / 'registration.json', registration)
        return extend_catalog(registration)


def extend_catalog(registration):
    if registration.get('completion_catalog_extended'):
        return registration
    jobs = registration['jobs']
    # A full same-protocol seed111 base is separate from the older87/89 base.
    original = dict(id='terminalbench_fixed_base_s111', role='local', benchmark='terminalbench',
        policy='fixed_base', seed=111, tasks=89, gateway_port=26450, priority='completion')
    jobs.append(dict(original, role='153', folder=str(old.folder(original)), kind='registered',
        original=original, workers=6, required=True, tier=0))
    paper = ROOT / 'artifacts/paper_baselines_round402_20261027'
    for job in tuning.read(paper / 'plan.json').get('jobs', []):
        if job.get('superseded_round407') or not job.get('counted_in_nine_evaluations'):
            continue
        jobs.append(dict(id='paper_' + job['id'], policy=job['policy'], seed=job['seed'],
            tasks=len(job['tasks']), folder=str(paper / 'jobs' / job['id']), benchmark=job['benchmark'],
            kind='paper', role=NEW[len(jobs) % 4], workers=job['concurrency'], required=True, tier=0,
            observe_only=True))
    coverage = [
        ('terminal_primary111', 'terminalbench', 89,
         ROOT / 'artifacts/progress_exploration_round355_20261025/jobs/38_typed_adaptive_stall_s111/terminal_scores.json', None),
        ('claw_primary111', 'clawarena', 19,
         ROOT / 'artifacts/clawarena_phase_exploration_round367_20261025/report.json', 'confirm375_ablate_error_types_s111'),
        ('claw_base111', 'clawarena', 19,
         ROOT / 'artifacts/clawarena_team_paired_round314_20261019/base/report.json', None)]
    for identifier, benchmark, tasks, path, profile in coverage:
        if identifier == 'claw_base111':
            # This completed historical report uses scenario records rather
            # than a count field; its coverage is explicit in those records.
            continue
        jobs.append(dict(id=identifier, policy=identifier, seed=111, tasks=tasks, folder=str(path.parent),
            coverage_file=str(path), profile=profile, benchmark=benchmark, kind='coverage',
            role='local', workers=0, required=True, tier=0, observe_only=True))
    for index, job in enumerate(jobs):
        job['port'] = 26200 + index
    registration['completion_catalog_extended'] = True
    tuning.write(RUN / 'registration.json', registration)
    return registration


def initialize_import(folder, campaign, imported, templates):
    from scripts import run_research_supplement_round326 as helper
    folder.mkdir(parents=True, exist_ok=True)
    links = {'runtime': campaign / 'assets/runtime',
        'runtime.tar.gz': helper.ASSETS / 'runtime.tar.gz', 'tasks.tar.gz': helper.ASSETS / 'tasks.tar.gz',
        'tasks_repair_round320.tar.gz': helper.ASSETS / 'tasks_repair_round320.tar.gz',
        'official_agent_runtime_round320.tar.gz': helper.ASSETS / 'official_agent_runtime_round320.tar.gz',
        'environment_overrides_round320': tuning.REFERENCE / 'environment_overrides_round390'}
    for name, target in links.items():
        (folder / name).symlink_to(target)
    (folder / 'private').mkdir(exist_ok=True)
    secret = folder / 'private/network_proxy_round315.json'
    shutil.copyfile(helper.SKILLS / 'private/network_proxy_round315.json', secret)
    secret.chmod(0o600)
    by_task = {row['task']: row for row in imported}
    fields = ['task', 'task_path', 'cpus', 'memory_mb', 'agent_timeout_sec', 'verifier_timeout_sec']
    rows = [by_task.get(t['task'], dict({k: t[k] for k in fields}, arm='thought05', phase='queued',
                                     valid=False, reward=None, attempts=[], attempt_limit=2)) for t in templates]
    tuning.write(folder / 'manifest.json', dict(rows=rows, imported_valid=len(imported),
        reuse='Exact recipe and same seed333; first valid outcome including zero; source artifacts retained.'))
    tuning.write(folder / 'retry_controller_round315.json', dict(workers={}))
    tuning.write(folder / 'manifest_before_retry_round315.json', dict(rows=rows))


def command(job, endpoint):
    if job['kind'] in ['audio433', 'audio437']:
        entry = 'run_claw_historical_audio_round437.py' if job['kind'] == 'audio437' else 'run_main_ablation_round404.py'
        return [str(tuning.PYTHON), '-u', str(ROOT / 'scripts' / entry),
                '--model', 'Qwen/Qwen3.5-35B-A3B', '--run-dir', job['campaign'],
                '--benchmark', 'clawarena', '--policy', job['policy'], '--seed', str(job['seed']),
                '--endpoints', endpoint, '--concurrency', str(job['workers']),
                '--per-endpoint-cap', '12', '--gateway-port', str(job['port'])]
    if job['kind'] in ['adaptation', 'diagnostic417', 'development435']:
        script = tuning.DRIVER if job['kind'] in ['adaptation', 'development435'] else ROOT / 'scripts/run_skills_ablation_round417.py'
        cmd = [str(tuning.PYTHON), '-u', str(script), '--campaign', job['campaign'],
            '--policy', job['policy'], '--seed', str(job['seed']), '--endpoint', endpoint,
            '--gateway-port', str(job['port']), '--concurrency', str(job['workers'])]
        if job['kind'] == 'adaptation':
            cmd += ['--profile-family', '428']
        elif job['kind'] == 'development435':
            cmd += ['--profile-family', '435']
        return cmd
    if job['kind'] == 'historical':
        return [str(tuning.PYTHON), '-u', str(ROOT / 'scripts/run_skills_resume_round389.py'),
            '--model', 'Qwen/Qwen3.5-35B-A3B', '--run-dir', job['campaign'], '--benchmark', 'skillsbench',
            '--policy', job['policy'], '--seed', str(job['seed']), '--endpoints', endpoint,
            '--concurrency', str(job['workers']), '--per-endpoint-cap', '12', '--gateway-port', str(job['port'])]
    cmd = old.command(job['original'], endpoint)
    if job['benchmark'] == 'terminalbench' and job['required']:
        cmd[cmd.index(str(old.DRIVER))] = str(ROOT / 'scripts/run_registered_completion_round428.py')
    cmd[cmd.index('--concurrency') + 1] = str(job['workers'])
    cmd[cmd.index('--gateway-port') + 1] = str(job['port'])
    return cmd


def configure_capacity(registration):
    from scripts.shared_endpoint_actor_reservations import CAP_CONFIG
    paths = {CAP_CONFIG, RUN / 'endpoint_capacity.json', diagnostics.RUN / 'endpoint_capacity.json'}
    for job in registration['jobs']:
        if job.get('campaign'):
            paths.add(Path(job['campaign']) / 'endpoint_capacity.json')
        if job['kind'] == 'registered':
            paths.add(old.RUN / job['original']['role'] / 'campaign/endpoint_capacity.json')
    for role in ['local', '147', '168', '189']:
        paths.add(tuning.RUN / role / 'endpoint_capacity.json')
    for path in paths:
        value = tuning.read(path)
        value.setdefault('endpoint_caps', {}).update({e.removeprefix('http://'): 12 for e in HOSTS.values()})
        tuning.write(path, value)


def report(registration):
    sync_main_import(registration)
    rows = []
    for job in registration['jobs']:
        n = count(job)
        rows.append(dict(id=job['id'], benchmark=job['benchmark'], completed=n, planned=job['tasks'],
                         required=job['required'], role=job['role'], complete=n >= job['tasks']))
    required = [r for r in rows if r['required']]
    ready = all(r['complete'] for r in required)
    tuning.write(RUN / 'control.json', dict(at=time.time(), core_complete=ready,
        managed_policies=[j['policy'] for j in registration['jobs'] if j['kind'] == 'registered' and j['required']],
        required_groups=len(required), completed_groups=sum(r['complete'] for r in required),
        missing_units=sum(max(0, r['planned'] - r['completed']) for r in required)))
    table = {}
    for job in registration['jobs']:
        if job['kind'] != 'adaptation' or job['seed'] != 333:
            continue
        valid = {r['task']: r['reward'] for r in tuning.read(Path(job['folder']) / 'manifest.json').get('rows', []) if r.get('valid')}
        table[job['policy']] = valid
    comparisons = []
    primary = table.get(MAIN, {})
    for policy, values in table.items():
        common = sorted(primary.keys() & values.keys())
        comparisons.append(dict(policy=policy, valid=len(values), planned=81, paired=len(common),
            main_mean=sum(primary[t] for t in common) / len(common) if common else None,
            comparison_mean=sum(values[t] for t in common) / len(common) if common else None))
    all_adapted = all(len(v) == 81 for v in table.values()) and len(table) == len(POLICIES)
    decision = 'awaiting_full_matched_controls_and_ablations'
    if all_adapted:
        m = sum(primary.values()) / 81
        controls = [sum(table[p].values()) / 81 for p in ['fixed_base', 'fixed_explore', 'skills_adapt_static_anchor428']]
        decision = 'full_seed333_positive_signal_requires_fresh_seed_confirmation' if m > max(controls) else 'full_seed333_does_not_establish_an_advantage_over_all_controls'
    tuning.write(RUN / 'skills_adaptation_report.json', dict(at=time.time(), candidate=MAIN,
        recipe='normal T0.6/p0; public-error/repetition-triggered recovery; adaptive window2',
        decision=decision, comparisons=comparisons, seed=333,
        comparison_type='same_tasks_native_seed_matching_not_established',
        seed_audit=str(ROOT / 'artifacts/skills_static_audit_round449_20261031/audit.json'),
        note='Old main imports subset-derived native seeds. Audit found48/49 native seed mismatches versus static controls. These are descriptive same-task comparisons, not controlled method-effect estimates. Missing infrastructure scores stay unknown; valid zeros are final.'))
    return rows, ready


def main_sources():
    return [tuning.RUN / '168' / block['name'] / 'jobs/skillsbench_skills_anchor060_zero416_s333'
            for block in tuning.prepare()['roles']['168']['blocks'][:2]]


def main_source_busy():
    return any(busy(dict(folder=str(folder))) for folder in main_sources())


def sync_main_import(registration):
    job = next(j for j in registration['jobs'] if j['policy'] == MAIN and j['seed'] == 333)
    if busy(job):
        return
    path = Path(job['folder']) / 'manifest.json'
    value = tuning.read(path)
    rows = {r['task']: r for r in value['rows']}
    changed = False
    for folder in main_sources():
        for row in tuning.read(folder / 'manifest.json').get('rows', []):
            if row.get('valid') and not rows[row['task']].get('valid'):
                rows[row['task']] = dict(copy.deepcopy(row), imported_from=str(folder / 'manifest.json'),
                                         imported_policy='skills_anchor060_zero416')
                changed = True
    if changed:
        value['rows'] = list(rows.values())
        value['imported_valid'] = sum(bool(r.get('valid')) for r in value['rows'])
        tuning.write(path, value)


def run():
    registration = prepare()
    configure_capacity(registration)
    with (RUN / 'queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        previous = tuning.read(RUN / 'status.json')
        active = previous.get('active', {}) if previous.get('host') == socket.gethostname() else {}
        attempts = previous.get('attempts', {})
        seed_cohorts = previous.get('seed_cohorts', [])
        last = {}
        children = {}
        while True:
            registration = tuning.read(RUN / 'registration.json')
            for name, child in list(children.items()):
                if child.poll() is not None:
                    children.pop(name)
            for name, record in list(active.items()):
                if not old.process_live(record['pid']):
                    active.pop(name); last[name] = time.time()
            with ThreadPoolExecutor(max_workers=8) as pool:
                states = dict(zip(HOSTS, pool.map(tuning.model_state, HOSTS.values())))
            rows, ready = report(registration)
            by_id = {r['id']: r for r in rows}
            elapsed = (time.time() - registration['start']) / 3600
            for job in sorted(registration['jobs'], key=lambda j: (j['tier'], j['benchmark'] == 'skillsbench')):
                if job.get('observe_only'):
                    continue
                if not admission_allowed():
                    continue
                if by_id[job['id']]['complete'] or job['id'] in active or busy(job):
                    continue
                if job['policy'] == MAIN and job['seed'] == 333 and main_source_busy():
                    continue
                if not job['required'] and (not ready or elapsed >= 15):
                    continue
                if not job['required']:
                    cohort = f"{job['benchmark']}:s{job['seed']}"
                    if cohort not in seed_cohorts:
                        optional_active = [name for name in active if not next(j['required'] for j in registration['jobs'] if j['id'] == name)]
                        if optional_active:
                            continue
                        group = [j for j in registration['jobs'] if not j['required']
                                 and j['benchmark'] == job['benchmark'] and j['seed'] == job['seed']]
                        estimate = sum(j.get('estimated_hours', 4.8) for j in group) / len(NEW)
                        if elapsed + estimate > 20:
                            continue
                        seed_cohorts.append(cohort)
                if (elapsed >= 20 and not job.get('finish_required')) or attempts.get(job['id'], 0) >= job.get('max_starts', 3 if job['benchmark'] == 'skillsbench' else 1):
                    continue
                if time.time() - last.get(job['id'], 0) < 180:
                    continue
                # Work stealing across new hosts; existing four keep their live
                # controllers and can take work after their request load drops.
                roles = [job['role']] + [r for r in NEW if r != job['role']]
                roles += [r for r in ['local', '147', '168', '169'] if states[r].get('requests', 99) <= 3]
                choices = []
                for role in roles:
                    if not states[role].get('ready'):
                        continue
                    same = [r for r in active.values() if r['role'] == role]
                    category = job['benchmark'] == 'skillsbench'
                    limit = 3 if category else registration.get('max_parallel_other_groups_per_host', 3)
                    if sum((r['benchmark'] == 'skillsbench') == category for r in same) >= limit:
                        continue
                    choices.append(role)
                if not choices:
                    continue
                role = min(choices, key=lambda r: (sum(a['role'] == r and a['benchmark'] == job['benchmark'] for a in active.values()),
                                                  0 if r == job['role'] else 1))
                env = tuning.environment()
                env.update(AGENTBAY_KEY_IDS=','.join(KEYS), AGENTBAY_KEY_SOFT_CAP='64', SKILLSBENCH_VM_PREPARATIONS='3')
                with (RUN / (job['id'] + '.log')).open('a') as log:
                    child = subprocess.Popen(command(job, HOSTS[role]), cwd=ROOT, env=env,
                        stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
                active[job['id']] = dict(pid=child.pid, role=role, benchmark=job['benchmark'], endpoint=HOSTS[role])
                children[job['id']] = child
                attempts[job['id']] = attempts.get(job['id'], 0) + 1
                print('START', job['id'], role, child.pid, flush=True)
            exhausted = [j['id'] for j in registration['jobs'] if j['required'] and not by_id[j['id']]['complete']
                and j['id'] not in active and attempts.get(j['id'], 0) >= j.get('max_starts', 3 if j['benchmark'] == 'skillsbench' else 1)]
            tuning.write(RUN / 'status.json', dict(at=time.time(), pid=os.getpid(), host=socket.gethostname(),
                phase='draining' if elapsed >= 20 else 'running', elapsed_hours=elapsed, model_states=states,
                active=active, attempts=attempts, core_complete=ready, jobs=rows, needs_attention=exhausted,
                seed_cohorts=seed_cohorts,
                key_ids=KEYS, key_soft_cap=64, physical_request_cap_per_host=12))
            recovery_pending = any(j.get('finish_required') and not by_id[j['id']]['complete']
                and attempts.get(j['id'], 0) < j.get('max_starts', 1) for j in registration['jobs'])
            if elapsed >= 20 and not active and not recovery_pending:
                return
            time.sleep(30)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepare', action='store_true')
    args = parser.parse_args()
    if args.prepare:
        registration = prepare(); configure_capacity(registration)
        rows, ready = report(registration)
        print(json.dumps(dict(jobs=len(rows), core_complete=ready, imported=registration['imported_main_valid'],
                              missing=sum(r['planned'] - r['completed'] for r in rows if r['required']))))
    else:
        run()
