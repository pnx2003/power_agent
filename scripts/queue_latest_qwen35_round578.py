"""Finish Qwen3.6, then validate its fixed candidate recipes on Qwen3.5."""
import argparse
import copy
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import urllib.request

R = Path('/cpfs01/pnx/power_agent')
sys.path.insert(0, str(R))
from scripts.assess_automation_tuning_round493 import outcomes

D = R/'artifacts/qwen35_latest_transfer_round578_20261112'
A = R/'artifacts/qwen36_automation_full_round571_20261110'
S = R/'artifacts/qwen36_skills_phase_round560_20261110'
PY = R/'artifacts/clawarena_team_env_round305/bin/python'
MODEL = 'Qwen/Qwen3.5-35B-A3B'
ENDPOINT = 'http://109.22.117.207:18610'
OP = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def read(p):
    return json.loads(p.read_text()) if p.exists() else {}


def write(p, value):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix('.tmp578')
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(p)


def alive(pid):
    try:
        return Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[0] != 'Z'
    except FileNotFoundError:
        return False


def valid_skills(paths):
    result = {}
    for folder in paths:
        for row in read(Path(folder)/'manifest.json').get('rows', []):
            if row.get('valid') and row.get('reward') is not None:
                result.setdefault(row['task'], float(row['reward']))
    return result


def fork_source(source, target):
    if target.exists():
        return
    target.mkdir(parents=True)
    for name in ['scripts', 'power_agent']:
        shutil.copytree(source/name, target/name, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    if (source/'third_party').exists():
        (target/'third_party').symlink_to(source/'third_party', target_is_directory=True)
    for path in target.rglob('*.py'):
        text = path.read_text()
        changed = text.replace('Qwen3.6-35B-A3B', 'Qwen3.5-35B-A3B')
        if changed != text:
            path.write_text(changed)


def prepare():
    if (D/'registration.json').exists():
        return read(D/'registration.json')
    slots = D/'request_slots'
    slots.mkdir(parents=True, exist_ok=True)
    skills = read(S/'mild_fcd/remaining/job.json')
    auto = read(A/'jobs/thought_diversity/job.json')
    jobs = []
    for name, template, port, count in [('skills_mild', skills, 47801, 81),
                                         ('automation_thought_diversity', auto, 47802, 600)]:
        source = D/'sources'/name
        fork_source(Path(template['source']), source)
        folder = D/name/'remaining'
        job = copy.deepcopy(template)
        for key in ['backend_migration573', 'skills_workers_by_phase562', 'tuning567',
                    'automation_slots567', 'automation_physical_cap571', 'full_roster571']:
            job.pop(key, None)
        job.update(id='qwen35_latest578_'+name, tag='qwen35', model=MODEL, served_model=MODEL,
                   source=str(source), folder=str(folder), tasks=list(template['seed_tasks']),
                   seed=111, endpoint=ENDPOINT, endpoints=[ENDPOINT], port=port, concurrency=6,
                   slot_directory=str(slots), endpoint_caps538={ENDPOINT:12},
                   prior_sources=[], reused={}, environment_preparation_limit=3)
        assert len(job['tasks']) == len(set(job['tasks'])) == count
        write(folder/'job.json', job)
        jobs.append(dict(name=name, folder=str(folder), spec=str(folder/'job.json'), planned=count,
                         benchmark=job['benchmark'], recipe=job.get('skills509', job.get('automation468'))))
    command = [x.replace('Qwen3.6-35B-A3B', 'Qwen3.5-35B-A3B')
               for x in read(R/'artifacts/local_qwen36_tp8_round574_20261112/launch.json')['command']]
    write(D/'model_launch.json', dict(command=command, model=MODEL, tp_size=8, native_port=18612))
    reg = dict(at=time.time(), jobs=jobs, model=MODEL, after='current_qwen36_round',
               completion_policy='Preserve raw results. Under five missing tasks per configuration may be scored zero, as previously authorized.',
               protocol='Full81 Skills mild recovery; full600 Automation thought diversity. Fixed seed111, unchanged official prompts/tools/budgets/evaluators. Reuse existing Base, original FCD, Sentry and ablation controls. No paper replacement before assessment.')
    write(D/'registration.json', reg)
    return reg


def env():
    value = {k:v for k,v in os.environ.items() if k.lower() not in ('http_proxy','https_proxy','all_proxy')}
    value.update(PYTHONPATH=str(R), PYTHONUNBUFFERED='1', AGENTBAY_LOG_LEVEL='CRITICAL',
                 OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    return value


def launch(folder, command, environment=None, label='supervisor'):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder/(label+'.log')).open('ab') as log:
        return subprocess.Popen([str(PY), str(R/'scripts/process_supervisor_round457.py'),
            '--state', str(folder/(label+'.json')), '--', *command], cwd=R,
            env=environment or env(), stdin=subprocess.DEVNULL, stdout=log, stderr=log)


def auto_values(job, extras):
    result = {}
    for folder in [*job['prior_sources'], job['folder'], *extras]:
        for task, value in outcomes(Path(folder)).items():
            result.setdefault(task, value['score'])
    return result


def finish_current_round():
    registration = read(A/'registration.json')
    jobs = [j for j in registration['jobs'] if j['variant'] in ('precision_mild','thought_diversity')]
    children = {}
    while True:
        summaries = []
        for item in jobs:
            variant = item['variant']
            template = read(Path(item['spec']))
            extras = sorted((D/'qwen36_backfill'/variant).glob('batch*'))
            values = auto_values(item, extras)
            missing = [t for t in template['seed_tasks'] if t not in values]
            original = read(Path(item['folder'])/'supervisor.json')
            original_running = alive(original.get('supervisor_pid', 0))
            eligible = [t for t in missing if not original_running or t not in template['tasks']]
            child = children.get(variant)
            if child is not None and child.poll() is not None:
                child.wait()
                children.pop(variant)
                child = None
            if eligible and child is None and len(extras) < 6:
                folder = D/'qwen36_backfill'/variant/f'batch{len(extras)+1}'
                gateway = read(Path(item['folder'])/'gateway_job.json')
                job = dict(template, id='qwen36_backfill578_'+variant+'_'+folder.name,
                           folder=str(folder), tasks=eligible, port=47810+jobs.index(item),
                           concurrency=2, full_roster571=True,
                           endpoint='http://127.0.0.1:18615', endpoints=['http://127.0.0.1:18615'],
                           endpoint_caps538={'http://127.0.0.1:18615':12},
                           slot_directory=gateway['slot_directory'])
                write(folder/'job.json', job)
                current_registration = read(A/'registration.json')
                for registered in current_registration['jobs']:
                    if registered['variant'] == variant and str(folder) not in registered['prior_sources']:
                        registered['prior_sources'].append(str(folder))
                write(A/'registration.json', current_registration)
                children[variant] = launch(folder, [str(PY), str(R/'scripts/run_automation_round567.py'),
                                                   '--job', str(folder/'job.json')])
            summaries.append(dict(variant=variant, completed=len(values), planned=600,
                                  missing=missing, mean=sum(values.values())/len(values) if values else None,
                                  original_running=original_running, backfill_running=variant in children))
        plan = read(S/'fast_pool_plan.json')
        skills = []
        for seed in [111,112]:
            for arm in ['mild_fcd','mild_static']:
                paths = [S/arm/p for p in ['pilot','confirmation','remaining']] if seed == 111 else list(map(Path, plan['arms'][arm]['sources']))
                values = valid_skills(paths)
                skills.append(dict(seed=seed, arm=arm, completed=len(values), planned=81,
                                   missing=81-len(values), reward_sum=sum(values.values())))
        write(D/'status.json', dict(at=time.time(), phase='finishing_qwen36', automation=summaries, skills=skills))
        if all(x['completed'] == 600 for x in summaries) and all(x['missing'] < 5 for x in skills):
            for child in children.values():
                child.wait()
            write(D/'qwen36_closeout.json', dict(at=time.time(), automation=summaries,
                skills=[dict(x, reported_mean=x['reward_sum']/81) for x in skills],
                policy='Apply the previously authorized under-five-missing-as-zero rule per Skills configuration; preserve all raw rows.'))
            return
        time.sleep(30)


def stop_owned(state):
    data = read(state)
    pid = data.get('supervisor_pid')
    if not pid or not alive(pid):
        return
    command = Path(f'/proc/{pid}/cmdline').read_bytes()
    if str(state).encode() not in command:
        raise RuntimeError('Service owner changed: '+str(state))
    os.kill(pid, signal.SIGTERM)
    deadline = time.time()+180
    while alive(pid):
        if time.time() > deadline:
            raise RuntimeError('Service still stopping: '+str(state))
        time.sleep(.5)


def switch_model(resume=False):
    write(D/'status.json', dict(at=time.time(), phase='switching_to_qwen35'))
    for arm in ['mild_fcd','mild_static','local_fast_mild_fcd','local_fast_mild_static']:
        write(S/arm/'remaining/stop_experiment_round532.json', dict(at=time.time(), reason='Current round closed; transfer to Qwen3.5'))
    states = [R/'artifacts/skills_environment_repair_round575_20261112/supervisor.json',
              R/'artifacts/skills_environment_repair_round575_20261112/download_disk_watch_v5_supervisor.json',
              A/'queue_supervisor.json',
              R/'artifacts/qwen36_remote_pool_round576_20261112/native_pool4/pool_supervisor.json',
              R/'artifacts/local_qwen36_tp8_round574_20261112/migration_supervisor.json']
    for state in ([] if resume else states):
        stop_owned(state)
    model = launch(D/'model', read(D/'model_launch.json')['command'])
    deadline = time.time()+2400
    while time.time() < deadline:
        if model.poll() is not None:
            raise RuntimeError('Qwen3.5 startup exited')
        try:
            with OP.open('http://127.0.0.1:18612/v1/models', timeout=5) as response:
                assert json.load(response)['data'][0]['id'] == MODEL
            body = dict(input_ids=[248045], sampling_params=dict(max_new_tokens=4, temperature=0), return_logprob=True)
            request = urllib.request.Request('http://127.0.0.1:18612/generate', data=json.dumps(body).encode(),
                                             headers={'Content-Type':'application/json'})
            with OP.open(request, timeout=120) as response:
                assert json.load(response)['meta_info']['output_token_logprobs']
            break
        except (OSError, ValueError, KeyError, AssertionError):
            time.sleep(10)
    else:
        raise RuntimeError('Qwen3.5 readiness timeout')
    proxy = launch(D/'proxy', [str(PY), str(R/'scripts/local_qwen36_proxy_round569.py')],
                   dict(env(), POWER_AGENT_BACKEND_URL='http://127.0.0.1:18612'))
    for _ in range(100):
        if proxy.poll() is not None:
            raise RuntimeError('Qwen3.5 proxy exited')
        try:
            with OP.open(ENDPOINT+'/v1/models', timeout=3) as response:
                assert json.load(response)['data'][0]['id'] == MODEL
            break
        except (OSError, ValueError, AssertionError):
            time.sleep(.5)
    else:
        raise RuntimeError('Qwen3.5 public endpoint not ready')
    write(R/'artifacts/local_qwen_service_current.json', dict(at=time.time(), model=MODEL,
        tp_size=8, endpoint=ENDPOINT, status=str(D/'status.json')))
    write(D/'model_verified.json', dict(at=time.time(), model=MODEL, tp_size=8, native_generate=True,
                                        endpoint=ENDPOINT, tokenizer='Qwen3.5-35B-A3B'))
    return model, proxy


def evaluate_qwen35(registration, services):
    children = {}
    attempts = {}
    download_watch = launch(D/'environment_watch', [str(PY),str(R/'scripts/watch_skills_downloads_round575.py')],
        dict(env(), SKILLS_WATCH_OUTPUT=str(D/'environment_watch'), SKILLS_WATCH_RUN_ROOT=str(D),
             SKILLS_WATCH_ARMS='skills_mild'))
    while True:
        if any(child.poll() is not None for child in services):
            raise RuntimeError('Qwen3.5 model service exited')
        rows = []
        for job in registration['jobs']:
            name = job['name']
            folder = Path(job['folder'])
            values = valid_skills([folder]) if job['benchmark']=='skillsbench' else {k:v['score'] for k,v in outcomes(folder).items()}
            child = children.get(name)
            if child is not None and child.poll() is not None:
                child.wait()
                children.pop(name)
            if len(values)<job['planned'] and name not in children and attempts.get(name,0)<3:
                children[name] = launch(folder, [str(PY), str(R/'scripts/run_experiment_job_round509.py'), '--job',job['spec']])
                attempts[name] = attempts.get(name,0)+1
            rows.append(dict(name=name, completed=len(values), planned=job['planned'],
                             mean=sum(values.values())/len(values) if values else None,
                             reported_mean=sum(values.values())/job['planned'], attempts=attempts.get(name,0)))
        done = all(x['completed']==x['planned'] for x in rows)
        exhausted = not children and all(attempts.get(j['name'],0)>=3 or next(x for x in rows if x['name']==j['name'])['completed']==j['planned'] for j in registration['jobs'])
        write(D/'status.json', dict(at=time.time(), phase='complete' if done else 'needs_attention' if exhausted else 'running_qwen35', jobs=rows))
        if done or exhausted:
            return
        time.sleep(30)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    D.mkdir(parents=True, exist_ok=True)
    with (D/'queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        registration = prepare()
        if args.prepare_only:
            print(json.dumps(dict(jobs=registration['jobs'], queued_after='current_qwen36_round')))
            return
        if not args.resume and not (D/'qwen36_closeout.json').exists():
            finish_current_round()
        if args.resume or not (D/'model_verified.json').exists():
            services = switch_model(resume=args.resume)
            evaluate_qwen35(registration, services)
        else:
            raise RuntimeError('Existing Qwen3.5 service requires explicit resume; no duplicate launch')
        while True:
            time.sleep(60)


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        write(D/'needs_attention.json', dict(at=time.time(), error=str(error)))
        raise
