"""Matched, manager-only phase sampling on the unchanged ClawArena-Team harness."""
import argparse
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import httpx

ROOT = Path('/cpfs01/pnx/power_agent')
R = ROOT/'artifacts/clawarena_phase_exploration_round367_20261025'
PYTHON = ROOT/'artifacts/clawarena_team_env_round305/bin/python'
DATA = ROOT/'third_party/ClawArena/ClawArena-Team/data/clawarena-team'
ENDPOINTS = [f'http://109.22.128.{n}:18600' for n in (167,160,170,139,147,161,149,168)]
ENDPOINTS.append('http://127.0.0.1:18610')
LIVE_SCENARIOS_PER_ENDPOINT=3
PILOT = ['s_board_governance_pack','s_clinical_trial_audit','s_dept_merger_planning',
         's_grant_compliance_review','s_observability_incident','s_radiology_case_review',
         's_research_digest_xl','s_security_pcap_triage']
PROFILES = ['fixed_explore','split_fixed_control','action_presence025','action_cool_presence025',
            'action_presence0','thought_t11_action0','thought_p075_action0',
            'fixed_t100_p025','fixed_t080_p050','typed_adaptive_stall','cool_anchor_typed']
INVENTORY = ROOT/'artifacts/research_supplement_round326_20261021/jobs/01_clawarena_fixed_base_s111/inventory.json'


def now():
    return datetime.now(timezone.utc).isoformat()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
    temporary.replace(path)


def load(path, default=None):
    return json.loads(path.read_text()) if path.exists() else default


def live(pid):
    try:
        return Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[0]!='Z'
    except FileNotFoundError:
        return False


def freeze_source(source):
    if source.exists():
        return
    for package in ('scripts','power_agent'):
        target=source/package
        target.mkdir(parents=True,exist_ok=True)
        for path in (ROOT/package).glob('*.py'):
            shutil.copy2(path,target/path.name)
        (target/'__init__.py').write_text('"""Frozen experiment modules."""\n')


def prepare():
    sys.path.insert(0,str(ROOT))
    from power_agent.progress_sampling_round355 import RECIPES
    if (R/'plan.json').exists():
        plan=load(R/'plan.json')
        plan['max_live_scenarios_per_endpoint']=plan.get('supplement_priority_round381',{}).get(
            'max_live_scenarios_per_endpoint',LIVE_SCENARIOS_PER_ENDPOINT)
        for i,name in enumerate(PROFILES):
            if any(p['name']==name for p in plan['profiles']):
                continue
            profile=dict(name=name,recipe=asdict(RECIPES[name]),scope='pilot')
            if profile['recipe']['errors'] or profile['recipe']['loops']:
                source=R/'source_round371'
                freeze_source(source)
                profile['source_snapshot']=str(source)
            plan['profiles'].append(profile)
            for j,sid in enumerate(plan['all_tasks']):
                plan['cases'].append(dict(id=f'{i+1:02}_{name}/{sid}',profile=name,scenario=sid,
                    endpoint=ENDPOINTS[j%len(ENDPOINTS)],phase='queued',attempts=[]))
        write(R/'plan.json',plan)
        return plan
    R.mkdir(parents=True,exist_ok=True)
    R.chmod(0o700)
    source = R/'source'
    freeze_source(source)
    inventory=load(INVENTORY)
    all_tasks=[r['scenario_id'] for r in inventory if r['status']=='queued']
    task_order=PILOT+[sid for sid in all_tasks if sid not in PILOT]
    profiles=[dict(name=name,recipe=asdict(RECIPES[name]) if name!='fixed_explore' else None,
                   scope='pilot') for name in PROFILES]
    cases=[]
    for i,profile in enumerate(profiles):
        for j,sid in enumerate(task_order):
            cases.append(dict(id=f'{i+1:02}_{profile["name"]}/{sid}',profile=profile['name'],
                scenario=sid,endpoint=ENDPOINTS[j%len(ENDPOINTS)],phase='queued',attempts=[]))
    plan=dict(at=now(),seed=111,profiles=profiles,pilot=PILOT,all_tasks=task_order,cases=cases,
        source=str(source),frozen_source=True,physical_request_cap_per_endpoint=8,
        max_live_scenarios_per_endpoint=LIVE_SCENARIOS_PER_ENDPOINT,manager_only=True,workers='fixed T.6/p0/top_p.95/top_k20',
        promotion='All8 matched pilot scenarios; paper SMS improvement >=2pp against fresh fixed_explore.',
        notes=['Exploratory seed111; independent validation required for claims.',
               'Keep first complete valid scenario, including zero; retry infrastructure only.',
               'Same scenario pinned to same endpoint across profiles.',
               'Official prompts, skills, verifiers, token limits and timeouts retained.'])
    write(R/'plan.json',plan)
    return plan


def health(endpoint):
    try:
        response=httpx.get(endpoint+'/model_info',trust_env=False,timeout=8)
        response.raise_for_status()
        info=response.json()
        ready='Qwen3.5-35B-A3B' in info.get('model_path','')
        return dict(backend=endpoint,phase='ready' if ready else 'wrong_model',checked_at_epoch=time.time())
    except httpx.HTTPError as exc:
        return dict(backend=endpoint,phase='unavailable',error=type(exc).__name__,checked_at_epoch=time.time())


def bootstrap(source, module):
    # Import frozen packages before legacy modules prepend ROOT to sys.path.
    return (f'import sys,runpy;sys.path.insert(0,{str(source)!r});'
            f'import scripts,power_agent;runpy.run_module({module!r},run_name="__main__")')


def selected_metadata(folder, sid, expected_ids):
    """Official final metadata plus complete round coverage, choosing earliest."""
    rows=[]
    for path in (folder/'runs').rglob('metadata.json'):
        row=load(path)
        if row.get('scenario_id')!=sid:
            continue
        actual=[r['id'] for r in row.get('rounds',[])]
        if len(actual)==len(expected_ids) and set(actual)==set(expected_ids):
            rows.append((float(row['finished_at']),path,row))
    return min(rows,key=lambda x:x[0]) if rows else None


def infrastructure_failures(folder):
    path=folder/'physical_calls.jsonl'
    if not path.exists():
        return []
    rows=[json.loads(line) for line in path.read_text().splitlines()]
    return [dict(status=r.get('status'),endpoint=r.get('endpoint')) for r in rows
            if r.get('status') is None or r['status']>=500]


def worker(folder):
    os.umask(0o077)
    job=load(folder/'job.json')
    source=Path(job['source_snapshot'])
    sys.path.insert(0,str(source))
    import scripts, power_agent
    assert str(scripts.__file__).startswith(str(source))
    assert str(power_agent.__file__).startswith(str(source))
    from scripts import run_research_supplement_round326 as helper
    helper.D=folder/'control'
    helper.PORT=job['port']
    env=helper.environment(folder)
    env.update(SKILLSBENCH_READINESS_FILES=str(R/'readiness'/f'{job["endpoint"].split("//")[1].split(":")[0]}.json'),
               SKILLSBENCH_BACKEND_ALLOWLIST=job['endpoint'],SKILLSBENCH_REQUIRE_READY_PRIMARY='1',
               TOKENIZERS_PARALLELISM='false',RAYON_NUM_THREADS='1',OMP_NUM_THREADS='1',
               MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
    for key in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','all_proxy','ALL_PROXY'):
        env.pop(key,None)
    gateway=None
    try:
        with (folder/'gateway.log').open('a') as log:
            gateway=subprocess.Popen([str(PYTHON),'-c',bootstrap(source,'scripts.research_sampling_gateway_round326')],
                cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
        write(folder/'worker_state.json',dict(at=now(),pid=os.getpid(),gateway_pid=gateway.pid,phase='gateway_start'))
        for _ in range(120):
            if gateway.poll() is not None:
                raise RuntimeError('gateway_exited')
            try:
                result=httpx.get(f'http://127.0.0.1:{job["port"]}/health',trust_env=False,timeout=2)
                if result.status_code==200 and result.json().get('backends')==[job['endpoint']]:
                    break
            except httpx.ConnectError:
                pass
            time.sleep(.5)
        else:
            raise RuntimeError('gateway_not_ready')
        helper.preflight(folder,job)
        write(folder/'worker_state.json',dict(at=now(),pid=os.getpid(),gateway_pid=gateway.pid,phase='benchmark'))
        result=helper.claw_job(folder,job,env,{})
        expected=[r['id'] for r in load(DATA/'scenarios'/job['fixed_scenario']/'questions.json')]
        selected=selected_metadata(folder,job['fixed_scenario'],expected)
        failures=infrastructure_failures(folder)
        if selected is not None and not failures:
            from clawarena_team.scoring.report import build_run_report
            _,path,metadata=selected
            report,_=build_run_report(job['id'],[metadata])
            write(folder/'selected.json',dict(at=now(),scenario=job['fixed_scenario'],valid=True,
                metadata_path=str(path),rounds=len(expected),passed=sum(r['passed'] for r in metadata['rounds']),
                mqs=report['composite']['MQS'],first_valid=True))
            result=dict(phase='finished',valid=True)
        else:
            result=dict(phase='infrastructure_failed' if failures else 'needs_attention',valid=False,
                        physical_failures=failures,metadata_complete=selected is not None)
        write(folder/'terminal.json',dict(at=now(),**result))
    except Exception as exc:
        phase='infrastructure_failed' if isinstance(exc,BlockingIOError) else 'needs_attention'
        write(folder/'terminal.json',dict(at=now(),phase=phase,valid=False,error=type(exc).__name__))
        raise
    finally:
        if gateway is not None and gateway.poll() is None:
            gateway.terminate()
            gateway.wait(timeout=30)


def aggregate(cases):
    if not cases:
        return None
    tcr=sum(c['passed'] for c in cases)/sum(c['rounds'] for c in cases)
    mqs=sum(c['mqs'] for c in cases)/len(cases)
    return dict(scenarios=len(cases),passed=sum(c['passed'] for c in cases),
                rounds=sum(c['rounds'] for c in cases),tcr=tcr,mqs=mqs,sms=tcr*mqs)


def report(plan):
    selected={c['id']:load(R/'cases'/c['id']/'selected.json') for c in plan['cases']}
    seed_controls={111:'fixed_explore'}
    seed_controls.update({int(k):v for k,v in plan.get('seed_controls',{}).items()})
    if plan.get('validation_selection'):
        seed_controls[222]=plan['validation_selection']['control_profile']
    control_by_seed={seed:{c['scenario']:selected[c['id']] for c in plan['cases']
                          if c['profile']==name and selected[c['id']] is not None}
                     for seed,name in seed_controls.items()}
    rows=[]
    for profile in plan['profiles']:
        seed=profile.get('seed',111)
        control=control_by_seed[seed]
        cases=[c for c in plan['cases'] if c['profile']==profile['name'] and selected[c['id']] is not None]
        paired=[c for c in cases if c['scenario'] in control]
        left=aggregate([selected[c['id']] for c in paired])
        right=aggregate([control[c['scenario']] for c in paired])
        rows.append(dict(profile=profile['name'],scope=profile['scope'],seed=seed,
                         stage=profile.get('stage','exploration'),valid=len(cases),
                         score=aggregate([selected[c['id']] for c in cases]),paired=left,control=right,
                         delta_sms=left['sms']-right['sms'] if left else None))
    result=dict(at=now(),profiles=rows)
    write(R/'report.json',result)
    return result


def run():
    plan=prepare()
    lock=(R/'controller.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    inventory=load(INVENTORY)
    while True:
        amendment=load(R/'additional_profiles_round375.json',{})
        if amendment:
            plan['confirmation_managed_round375']=True
            plan.setdefault('seed_controls',{}).update(amendment.get('seed_controls',{}))
            for profile in plan['profiles']:
                if profile['name'] in amendment.get('force_full',[]):profile['scope']='full'
            for profile in amendment.get('profiles',[]):
                if any(p['name']==profile['name'] for p in plan['profiles']):continue
                plan['profiles'].append(profile)
                for i,sid in enumerate(plan['all_tasks']):
                    plan['cases'].append(dict(id=profile['name']+'/'+sid,profile=profile['name'],scenario=sid,
                        endpoint=ENDPOINTS[i%len(ENDPOINTS)],phase='queued',attempts=[]))
        health_rows=[health(endpoint) for endpoint in ENDPOINTS]
        for row in health_rows:
            host=row['backend'].split('//')[1].split(':')[0]
            write(R/'readiness'/f'{host}.json',row)
        ready={r['backend'] for r in health_rows if r['phase']=='ready'}
        if plan.get('allow_unavailable_endpoint_failover_round381') and ready:
            assigned=Counter(c['endpoint'] for c in plan['cases'] if c['phase'] in ('running','queued') and c['endpoint'] in ready)
            for case in plan['cases']:
                if case['phase']=='queued' and case['endpoint'] not in ready:
                    case.setdefault('original_endpoint_round381',case['endpoint'])
                    case['endpoint']=min(ready,key=lambda e:(assigned[e],e));assigned[case['endpoint']]+=1
        for case in plan['cases']:
            selected=load(R/'cases'/case['id']/'selected.json')
            if selected is not None:
                case['phase']='finished'
                continue
            if case['phase'] in ('running','needs_attention') and not live(case['worker_pid']):
                attempt=case['attempts'][-1]
                terminal=load(Path(attempt['folder'])/'terminal.json',{})
                accepted=load(Path(attempt['folder'])/'selected.json')
                if accepted is not None:
                    write(R/'cases'/case['id']/'selected.json',accepted)
                    case['phase']='finished'
                elif (terminal.get('phase')=='infrastructure_failed' or terminal.get('error')=='BlockingIOError') and len(case['attempts'])<3:
                    case['phase']='queued'
                else:
                    case['phase']='needs_attention'
        summary=report(plan)
        for profile in plan['profiles']:
            if profile['scope']!='pilot' or profile['name']=='fixed_explore':
                continue
            pilot=[load(R/'cases'/f'{PROFILES.index(profile["name"])+1:02}_{profile["name"]}'/sid/'selected.json') for sid in PILOT]
            anchor=[load(R/'cases'/'01_fixed_explore'/sid/'selected.json') for sid in PILOT]
            if all(pilot) and all(anchor) and aggregate(pilot)['sms']-aggregate(anchor)['sms']>=.02:
                profile.update(scope='full',promoted_at=now())
                plan['profiles'][0]['scope']='full'
        from power_agent.clawarena_validation_round374 import freeze_validation
        if freeze_validation(plan,summary,R,ENDPOINTS):
            write(R/'validation_selection.json',plan['validation_selection'])
            write(R/'plan.json',plan)
        active=Counter(c['endpoint'] for c in plan['cases'] if c['phase']=='running' and live(c['worker_pid']))
        for endpoint in ENDPOINTS:
            if endpoint not in ready:
                continue
            while active[endpoint]<plan['max_live_scenarios_per_endpoint']:
                from power_agent.experiment_priority_round376 import defer
                eligible_profiles={p['name'] for p in plan['profiles']
                    if not defer(p.get('policy',p['name']),p.get('seed',111),'clawarena')}
                pending=[c for c in plan['cases'] if c['endpoint']==endpoint and c['phase']=='queued'
                         and c['profile'] in eligible_profiles
                         and (c['scenario'] in PILOT or next(p for p in plan['profiles'] if p['name']==c['profile'])['scope']=='full')]
                if not pending:
                    break
                case=pending[0]
                folder=R/'cases'/case['id']/f'attempt{len(case["attempts"])+1}'
                folder.mkdir(parents=True,exist_ok=True)
                profile=next(p for p in plan['profiles'] if p['name']==case['profile'])
                job=dict(id=case['id'].replace('/','_'),benchmark='clawarena',
                         policy=profile.get('policy',profile['name']),seed=profile.get('seed',111),
                         tasks=[case['scenario']],fixed_scenario=case['scenario'],endpoint=endpoint,
                         port=19000+plan['cases'].index(case),source_snapshot=profile.get('source_snapshot',plan['source']),shared_physical_slots=True)
                if profile['recipe'] is not None:
                    field='progress_profile' if profile['recipe']['errors'] or profile['recipe']['loops'] else 'phase_profile'
                    job[field]=profile['recipe']
                write(folder/'job.json',job)
                write(folder/'inventory.json',inventory)
                env=dict(os.environ)
                for key in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','all_proxy','ALL_PROXY'):
                    env.pop(key,None)
                try:
                    with (folder/'worker.log').open('a') as log:
                        child=subprocess.Popen([str(PYTHON),str(ROOT/'scripts/explore_clawarena_phases_round367.py'),
                            '--worker',str(folder)],cwd=ROOT,env=env,stdin=subprocess.DEVNULL,
                            stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                except BlockingIOError:
                    write(R/'coordinator_admission_retry.json',dict(at=now(),case=case['id'],error='EAGAIN'))
                    break
                case.update(phase='running',worker_pid=child.pid)
                case['attempts'].append(dict(folder=str(folder),pid=child.pid,started_at=now()))
                active[endpoint]+=1
        write(R/'plan.json',plan)
        write(R/'status.json',dict(at=now(),pid=os.getpid(),ready_endpoints=sorted(ready),
            running=[dict(id=c['id'],pid=c['worker_pid'],endpoint=c['endpoint']) for c in plan['cases']
                     if c['phase']=='running'],finished=sum(c['phase']=='finished' for c in plan['cases']),
            needs_attention=[c['id'] for c in plan['cases'] if c['phase']=='needs_attention']))
        time.sleep(30)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--worker',type=Path)
    parser.add_argument('--prepare',action='store_true')
    args=parser.parse_args()
    if args.worker:
        worker(args.worker)
    elif args.prepare:
        prepare()
    else:
        run()
