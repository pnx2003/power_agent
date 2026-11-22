"""Persistent multi-server screen, full-task promotion and independent validation.

seed111 is exploratory throughout. A promoted candidate reuses its first valid
pilot grades; final seed222 comparisons are fresh and separately reported.
"""
import argparse
from dataclasses import asdict
import fcntl
import json
import os
from pathlib import Path
import random
import shutil
import signal
import subprocess
import sys
import time

ROOT = Path('/cpfs01/pnx/power_agent')
sys.path.insert(0, str(ROOT))
for key in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','all_proxy','ALL_PROXY'):
    os.environ.pop(key, None)

from scripts import run_terminal_research_round335 as terminal
from scripts import run_research_supplement_round326 as campaign
from scripts.shared_endpoint_actor_reservations import process_live, snapshot
from power_agent.progress_sampling_round355 import RECIPES

R = ROOT/'artifacts/progress_exploration_round355_20261025'
OLD = ROOT/'artifacts/research_supplement_round326_20261021'
SOURCE = R/'terminal_source'
ENDPOINTS = [f'http://109.22.128.{n}:18600' for n in (167,160,170,139,147,161,149,168)]
ENDPOINTS.append('http://127.0.0.1:18610')
PYTHON = str(terminal.TB_PYTHON)


def write(path, value):
    campaign.write(path, value)


def prepare():
    R.mkdir(parents=True, exist_ok=True)
    path = R/'plan.json'
    if path.exists():
        return json.loads(path.read_text())
    if not SOURCE.exists():
        shutil.copytree(OLD/'terminal_source_round348', SOURCE,
                        ignore=shutil.ignore_patterns('__pycache__','*.log'))
    for name in ['progress_sampling_round355.py','tb21_progress_sampling_round355.py']:
        shutil.copyfile(ROOT/'power_agent'/name, SOURCE/'power_agent'/name)
    shutil.copyfile(ROOT/'scripts/shared_endpoint_actor_reservations.py',
                    SOURCE/'scripts/shared_endpoint_actor_reservations.py')
    tasks = sorted(json.loads((SOURCE/'templates.json').read_text()))
    random.Random(355).shuffle(tasks)
    pilot = tasks[:24]
    baseline = OLD/'jobs/53_terminalbench_fixed_explore_s111/terminal_scores.json'
    controls = json.loads(baseline.read_text())['scores']
    jobs = []
    for index, name in enumerate(RECIPES, 1):
        jobs.append(dict(id=f'{index:02}_{name}_s111', benchmark='terminalbench', policy=name,
            seed=111, scope='pilot', tasks=pilot, full_tasks=tasks, source_snapshot=str(SOURCE),
            agent_import_path='power_agent.tb21_progress_sampling_round355:ProgressSamplingAgent',
            native_request_slot_admission=True, live_trial_limit=16, per_backend_live_trial_limit=16,
            attempt_limit=3, recipe=asdict(RECIPES[name]), stage='pilot', state='queued'))
    plan = dict(at=campaign.now(), endpoints=ENDPOINTS, per_endpoint_cap=8,
        maximum_parallel_batches=24, prepared_trial_target=128, model='Qwen/Qwen3.5-35B-A3B',
        pilot_tasks=pilot, confirmation_tasks=tasks[24:48], full_tasks=tasks,
        pilot_task_selection='Deterministic shuffled task names, seed355; not selected by reward.',
        control_source=str(baseline), control_scores=controls,
        promotion='After all24 valid pilot grades, extend to89 if net passes versus fixed_explore >=1.',
        validation='After full89 exceeds fixed_explore by >=2 tasks, freeze and run candidate and fixed_explore seed222.',
        interpretation='All seed111 scores are exploratory; validation is separate, never best-seed selection.',
        fidelity='Official task instructions, CPU/memory, image, verifier, model, context/output budgets and timeouts unchanged.',
        accounting='First valid official grade retained, including zero; unknown infrastructure errors are not failures.',
        server_access='HTTP only; all proxy variables unset.',
        existing_model_servers='No model server lifecycle changes.', jobs=jobs)
    write(path, plan)
    return plan


def ready():
    path = R/'endpoints.json'
    return json.loads(path.read_text()).get('ready', []) if path.exists() else []


def probe(endpoint):
    result = dict(endpoint=endpoint, at=campaign.now())
    try:
        with campaign.httpx.Client(trust_env=False, timeout=4) as client:
            response = client.get(endpoint+'/model_info'); response.raise_for_status()
            info = response.json()
            result.update(ready=info.get('model_path','').rstrip('/').endswith('Qwen3.5-35B-A3B'),
                          model_path=info.get('model_path'))
            response = client.get(endpoint+'/get_load'); response.raise_for_status()
            load = response.json(); rows = load if isinstance(load,list) else [load]
            result['running_requests'] = sum(x.get('num_reqs',0) for x in rows)
    except campaign.httpx.HTTPError as exc:
        result.update(ready=False, error_type=type(exc).__name__)
    return result


def worker(job_id):
    plan = json.loads((R/'plan.json').read_text())
    ordinal = next(i for i,j in enumerate(plan['jobs']) if j['id'] == job_id)
    job = dict(plan['jobs'][ordinal])
    folder = R/'jobs'/job_id
    folder.mkdir(parents=True, exist_ok=True)
    if job['stage']=='pilot' and not (folder/'terminal_manifest.json').exists():
        offset = (2*ordinal) % len(job['tasks'])
        job['tasks'] = job['tasks'][offset:] + job['tasks'][:offset]
        job['task_order_note'] = 'Rotate task order only to stagger image preparation; identical24-task set.'
    write(folder/'job.json', job)
    campaign.D = R
    def spread_ready():
        endpoints = ready()
        if not endpoints: return []
        offset = ordinal % len(endpoints)
        return endpoints[offset:] + endpoints[:offset]
    terminal.ready_states = spread_ready
    env = dict(os.environ, RESEARCH_BACKGROUND_JOB='1')
    status = dict(at=campaign.now(), pid=os.getpid(), phase='running', job=job_id,
                  policy=job['policy'], benchmark='terminalbench', stage=job['stage'])
    terminal.run_job(folder, job, env, status)


def scores(job):
    p = R/'jobs'/job['id']/'terminal_scores.json'
    raw = json.loads(p.read_text())['scores'] if p.exists() else {}
    return {t:v for t,v in raw.items() if t in job['tasks'] and v in (0,1)}


def live_manifest_actors(job):
    path=R/'jobs'/job['id']/'terminal_manifest.json'
    if not path.exists():return []
    return [row['pid'] for row in json.loads(path.read_text())['rows']
            if row.get('pid') and process_live(row['pid'])]


def fresh_fork_failure(job):
    path=R/'jobs'/job['id']/'worker.log'
    if not path.exists():return False
    size=path.stat().st_size
    if size==job.get('recovered_fork_log_size'):return False
    with path.open('rb') as stream:
        stream.seek(max(0,size-4096));tail=stream.read().decode(errors='replace').strip()
    if not tail.endswith('BlockingIOError: [Errno 11] Resource temporarily unavailable'):return False
    job['recovered_fork_log_size']=size
    return True


def control_scores(plan, job):
    if job['seed'] == 111:
        return plan['control_scores']
    control_policy = plan.get('validation_selection',{}).get('control_policy','fixed_explore')
    control = next((j for j in plan['jobs'] if j['policy']==control_policy
                    and j['seed']==job['seed']), None)
    return scores(control) if control and control['id'] != job['id'] else {}


def trial_reservation(job):
    """Reserve preparation capacity for ungraded tasks, including pending spawns."""
    return min(int(job.get('live_trial_limit',16)), max(0,len(job['tasks'])-len(scores(job))))


def admissions(plan):
    from power_agent.experiment_priority_round376 import defer
    running=[j for j in plan['jobs'] if j['state']=='running']
    used=sum(trial_reservation(j) for j in running)
    target=plan.get('prepared_trial_target',128)
    queued=sorted((j for j in plan['jobs'] if j['state']=='queued' and not defer(j['policy'],j['seed'],'terminalbench')),
                  key=lambda j:(0 if scores(j) else 1,
                      {'validation':0,'replication':0,'full':1,'ablation':1,'pilot':2}[j['stage']],
                      j.get('priority',2),len(j['tasks'])-len(scores(j))))
    result=[]
    for job in queued:
        needed=trial_reservation(job)
        if len(running)+len(result)>=plan.get('maximum_parallel_batches',24):break
        limit=target+(plan.get('full_run_preparation_headroom',16) if job['stage'] in ('full','validation') else 0)
        if used+needed>limit:continue
        result.append(job);used+=needed
    return result


def extend_scope(plan, job, values, delta, selection):
    job.update(tasks=plan['full_tasks'],stage='full',scope='full',state='queued')
    write(R/'jobs'/job['id']/'promotion.json',dict(at=campaign.now(),pilot_scores=values,
        observed_pilot_tasks=len(values),net_passes=delta,control_source=plan['control_source'],
        new_scope=len(plan['full_tasks']),selection=selection,exploratory=True,
        first_valid_grades_preserved=True,incomplete_screen_can_favor_fast_tasks=selection=='early_screen'))


def early_gain(plan, job):
    if job['stage']!='pilot' or job['state']!='running':return None
    values=scores(job);common=set(values)&set(plan['control_scores'])
    delta=sum(values[t]-plan['control_scores'][t] for t in common)
    return (values,delta) if len(common)>=16 and delta>=2 else None


def extend_live_pilot(plan, job):
    candidate=early_gain(plan,job)
    if candidate is None:return False
    pid=job['pid']
    # Stop only the batch coordinator. Trial actors have independent sessions
    # and are adopted from their manifest PIDs by the next coordinator.
    try:command=Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')
    except FileNotFoundError:return False
    if b'--worker' not in command or job['id'].encode() not in command:return False
    try:os.kill(pid,signal.SIGTERM)
    except ProcessLookupError:return False
    for _ in range(60):
        if not process_live(pid):break
        time.sleep(.05)
    else:return False
    values,delta=candidate
    extend_scope(plan,job,values,delta,'early_screen')
    job['scope_extension_from_worker_pid']=pid
    return True


def promote(plan, job):
    values = scores(job)
    if len(values) != len(job['tasks']):
        job['state'] = 'needs_attention'
        return
    control = control_scores(plan, job)
    common = sorted(set(values)&set(control))
    delta = sum(values[t]-control[t] for t in common)
    job.update(valid=len(values), passed=sum(values.values()), control_passed=sum(control[t] for t in common),
               common_n=len(common), net_passes=delta)
    if job['stage'] == 'pilot' and delta >= 1:
        extend_scope(plan,job,values,delta,'completed_pilot')
        return
    job['state'] = 'finished'


def intervention_observed(job):
    """A config name or trigger flag alone is not evidence of changed decoding."""
    path=R/'jobs'/job['id']/'terminal_scores.json'
    if not path.exists():return False
    cache=json.loads(path.read_text())
    recipe=job.get('recipe',{})
    base=dict(temperature=recipe.get('thought_temperature',1.),
              presence_penalty=recipe.get('thought_presence',.5),top_p=.95,top_k=20)
    for task,outcome in cache.get('selected_outcomes',{}).items():
        if task not in job['tasks']:continue
        row=json.loads(Path(outcome).read_text())
        phases=(row.get('actor_metadata') or {}).get('metadata',{}).get('registered_sampling_round335',{}).get('phases',[])
        replies={}
        for phase in phases:
            if phase.get('returned_tokens',0)<=0:continue
            params=phase.get('parameters',{})
            if any(params.get(k,v)!=v for k,v in base.items()):return True
            serial=phase.get('reply_serial')
            if serial is not None:replies[serial]=replies.get(serial,0)+1
        if job.get('recipe',{}).get('always_split') and any(n>1 for n in replies.values()):return True
    return False


def freeze_validation(plan):
    """Select once after all exploratory work, using the best completed control."""
    if plan.get('confirmation_managed_round375'):return
    exploration = [j for j in plan['jobs'] if j['seed']==111]
    if plan.get('validation_selection') or any(j['state'] in ('queued','running') for j in exploration):
        return
    controls = [(sum(plan['control_scores'].values()), 'fixed_explore', None)]
    candidates = []
    inactive=[]
    for job in exploration:
        values = scores(job)
        if len(values) != len(plan['full_tasks']): continue
        entry = (sum(values.values()), job['policy'], job)
        if job['policy'].startswith('fixed_') or job['policy']=='split_fixed_control': controls.append(entry)
        elif intervention_observed(job):candidates.append(entry)
        else:inactive.append(dict(id=job['id'],policy=job['policy'],passed=entry[0],
                                  note='No observed decoding intervention; not eligible as evidence of method gain.'))
    plan['full_conditions_without_observed_intervention']=inactive
    if not candidates: return
    best = max(candidates,key=lambda e:e[:2])
    control = max(controls,key=lambda e:e[:2])
    if best[0] < control[0]+2:
        plan['screen_result'] = dict(at=campaign.now(), candidate=best[1], candidate_passed=best[0],
            control=control[1], control_passed=control[0], decision='No independent validation yet; incremental gain gate not met.')
        return
    selection = dict(at=campaign.now(), candidate_policy=best[1], control_policy=control[1],
        candidate_passed=best[0],control_passed=control[0], exploratory_seed=111,validation_seed=222,
        frozen_before_validation=True, all_exploratory_batches_terminal=True,
        same_task_same_endpoint=True)
    plan['validation_selection'] = selection
    write(R/'validation_selection.json',selection)
    for entry in (best,control):
        policy = entry[1]
        template = entry[2] or dict(best[2],policy='fixed_explore',source_snapshot=str(SOURCE),
            agent_import_path='power_agent.tb21_registered_sampling_round335:RegisteredTerminalAgent')
        if entry[2] is None:
            template.pop('recipe',None)
        new = dict(template,id=f'validate_{policy}_s222',seed=222,stage='validation',
                   scope='full',state='queued',tasks=plan['full_tasks'],
                   task_endpoints={t:ENDPOINTS[i%len(ENDPOINTS)] for i,t in enumerate(plan['full_tasks'])})
        for key in ['pid','worker_exit_code','valid','passed','control_passed','common_n','net_passes','started_at']:
            new.pop(key,None)
        plan['jobs'].append(new)


def run():
    R.mkdir(parents=True, exist_ok=True)
    with (R/'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        plan = prepare()
        children = {}
        last_probe = 0.
        while True:
            additions = R/'additional_jobs.json'
            if additions.exists():
                amendment=json.loads(additions.read_text())
                if amendment.get('confirmation_managed_round375'):
                    plan['confirmation_managed_round375']=True
                for extra in amendment['jobs']:
                    if not any(j['id']==extra['id'] for j in plan['jobs']):
                        plan['jobs'].append(extra)
            if time.monotonic()-last_probe >= 30:
                # Local thread quotas have actually killed both coordinators.
                # Health requests are short; avoid creating8 temporary threads.
                health = [probe(endpoint) for endpoint in ENDPOINTS]
                write(R/'endpoints.json', dict(at=campaign.now(), ready=[x['endpoint'] for x in health if x['ready']], health=health))
                last_probe = time.monotonic()
            for job in list(plan['jobs']):
                if job.get('state') != 'running': continue
                if early_gain(plan,job) is not None and process_live(job.get('pid')):
                    if extend_live_pilot(plan,job):
                        children.pop(job['id'],None)
                        continue
                child = children.get(job['id'])
                alive = child.poll() is None if child else process_live(job.get('pid'))
                if alive: continue
                if child:
                    job['worker_exit_code'] = child.returncode
                    del children[job['id']]
                actors=live_manifest_actors(job)
                fork_failure=fresh_fork_failure(job)
                if len(scores(job))<len(job['tasks']) and (actors or fork_failure):
                    job.update(state='queued',coordinator_recovery_at=campaign.now(),
                               preserved_actor_pids=actors)
                    continue
                promote(plan, job)
            freeze_validation(plan)
            if ready():
                # Fill long-task tails without raising the physical generation cap.
                for job in admissions(plan):
                    folder = R/'jobs'/job['id']; folder.mkdir(parents=True,exist_ok=True)
                    # Persist the updated full scope before workers read it.
                    write(R/'plan.json',plan)
                    try:
                        with (folder/'worker.log').open('a') as log:
                            child = subprocess.Popen([PYTHON,str(Path(__file__).resolve()),'--worker',job['id']],
                                cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                                start_new_session=True)
                    except BlockingIOError:
                        write(R/'coordinator_admission_retry.json',dict(at=campaign.now(),job=job['id'],error='EAGAIN'))
                        break
                    job.update(state='running',pid=child.pid,started_at=campaign.now())
                    children[job['id']] = child
            rows=[]
            for job in plan['jobs']:
                vals=scores(job); control=control_scores(plan,job); common=set(vals)&set(control)
                rows.append(dict(id=job['id'],stage=job['stage'],state=job['state'],seed=job['seed'],
                    valid=len(vals),planned=len(job['tasks']),passed=sum(vals.values()),
                    paired_n=len(common),control_passed=sum(control[t] for t in common),
                    net_passes=sum(vals[t]-control[t] for t in common)))
            claims=snapshot(include_released_history=False)
            endpoint_slots={e:sum(c['slots'] for c in claims['reservations'] if c['endpoint']==e.removeprefix('http://')) for e in ENDPOINTS}
            write(R/'status.json',dict(at=campaign.now(),pid=os.getpid(),phase='running',
                ready_endpoints=ready(),native_slots=endpoint_slots,
                reserved_preparation_trials=sum(trial_reservation(j) for j in plan['jobs'] if j['state']=='running'),
                prepared_trial_target=plan.get('prepared_trial_target',128),
                full_run_preparation_headroom=plan.get('full_run_preparation_headroom',16),jobs=rows))
            write(R/'plan.json',plan)
            time.sleep(15)


if __name__ == '__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--worker');parser.add_argument('--prepare-only',action='store_true')
    args=parser.parse_args()
    if args.worker:worker(args.worker)
    elif args.prepare_only:print(json.dumps(dict(root=str(R),jobs=len(prepare()['jobs']))))
    else:run()
