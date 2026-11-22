"""Earlier support-collapse escape with fresh task controls on drained endpoints."""
import argparse
import asyncio
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import os

ROOT = Path('/cpfs01/pnx/power_agent')
sys.path[:0] = [str(ROOT), '/cpfs01/pnx/terminal-bench-2-1']
from scripts.shared_endpoint_actor_reservations import process_live, snapshot, canonical_endpoint
from scripts.tb21_full80k_round84 import official_score_valid
from scripts.tb21_grounded_repair_round73 import write
from scripts.sampling_confirmation_round171 import paired_summary, endpoints_ready
from scripts.sampling_feedback_confirmation_round235 import select_development_candidate

ART = ROOT/'artifacts'
TAG = 'qwen35_singleton_length_screen_round269_20261017'
SOURCE = ART/('tb21_source_'+TAG)
MANIFEST = ART/('tb21_manifest_'+TAG+'.json')
STATIC = ART/('tb21_static_manifest_'+TAG+'.json')
QUEUE = ART/('tb21_queue_'+TAG+'.json')
REPORT = ART/('tb21_analysis_'+TAG+'.json')
AUDIT = ART/('sampling_mechanism_audit_'+TAG+'.json')
GATE = ART/'singleton_length_start_gate_round269_20261017.json'
STATE = ART/'singleton_length_pipeline_round269_20261017.json'
PYTHON = '/cpfs01/pnx/miniconda3/envs/tb2.1/bin/python'
PRIMARY = 'singleton_length_thought_native'
ARMS = ['native_stats', 'code_recipe', 'chunk_length_thought_control', PRIMARY]
PAIRS = [(PRIMARY,b) for b in ['native_stats','code_recipe','chunk_length_thought_control']]+[('chunk_length_thought_control','code_recipe')]
PREVIOUS = 'qwen35_length_thought_screen_round255_20261017'
TRANSPORT = ART/'singleton_length_diagnostic_round265_20261017'
PROTOCOL = ART/'singleton_length_protocol_round269_20261017/protocol.json'


def prepare():
    if MANIFEST.exists():
        return json.loads(MANIFEST.read_text())
    from dotenv import load_dotenv
    from harbor.models.trial.config import TrialConfig
    from power_agent.code_recipe_sampling_round157 import CodeRecipeAgent
    from power_agent.singleton_length_thought_round264 import SingletonLengthThoughtAgent
    load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env')
    protocol = json.loads(PROTOCOL.read_text())
    assert protocol['tag']==TAG and protocol['primary']==PRIMARY
    previous = json.loads((ART/('tb21_manifest_'+PREVIOUS+'.json')).read_text())
    shutil.copytree(previous['source_snapshot'], SOURCE, ignore=shutil.ignore_patterns('__pycache__'))
    for source in protocol['sources']:
        current, frozen = Path(source['path']), Path(source['snapshot'])
        assert current.read_bytes()==frozen.read_bytes()
        shutil.copyfile(frozen, SOURCE/current)
    for relative in ['scripts/audit_singleton_length_round267.py','scripts/tb21_singleton_length_screen_round269.py']:
        shutil.copyfile(ROOT/relative, SOURCE/relative)
    driver=SOURCE/'scripts/tb21_two_machine_round68.py'
    traced=driver.read_text()
    assert traced.count('native_public_progress_requests_round225.jsonl')==1
    assert traced.count('phase_recipe_requests_round190.jsonl')==1
    compile(traced,str(driver),'exec')
    configs=ART/('tb21_configs_'+TAG)
    configs.mkdir(exist_ok=True)
    classes=dict(native_stats=CodeRecipeAgent,code_recipe=CodeRecipeAgent,
                 chunk_length_thought_control=SingletonLengthThoughtAgent,singleton_length_thought_native=SingletonLengthThoughtAgent)
    imports=dict(native_stats='power_agent.code_recipe_sampling_round157:CodeRecipeAgent',
        code_recipe='power_agent.code_recipe_sampling_round157:CodeRecipeAgent',
        chunk_length_thought_control='power_agent.singleton_length_thought_round264:SingletonLengthThoughtAgent',
        singleton_length_thought_native='power_agent.singleton_length_thought_round264:SingletonLengthThoughtAgent')
    rows,constructors=[],[]
    for index,spec in enumerate(protocol['rows']):
        arm,task=spec['arm'],spec['task']
        config=json.loads(Path(spec['original_configuration']).read_text())
        name=f'tb21-{arm}-{task}-{TAG}'
        config.update(trial_name=name,trials_dir=str(ART/('tb21_trials_'+TAG)))
        config['agent'].update(name='single-path-'+arm,concurrency_group=name,import_path=imports[arm])
        kwargs=config['agent']['kwargs']
        kwargs.update(experiment_arm=arm,api_base=spec['endpoint'],
            repair_index_path=str(SOURCE/'repair_memory.json'),
            experience_index_path=str(SOURCE/'compiled_training_experience.json'))
        assert kwargs['llm_kwargs']['max_tokens']==80000
        assert config['environment_build_timeout_multiplier']==10.
        assert config['agent'].get('override_timeout_sec') is None
        assert kwargs['sampling_budget_sec']==spec['original_agent_timeout_sec']
        TrialConfig.model_validate(config)
        if index<4:
            agent=classes[arm](model_name=config['agent']['model_name'],logs_dir=configs,**kwargs)
            assert agent._llm.max_tokens==80000 and not agent._llm.full_action_mh
            constructors.append(dict(arm=arm,reply_cap=agent._llm.max_tokens,
                initial_temperature=agent._incumbent_temperature))
            asyncio.run(agent._llm._client.aclose())
        path=configs/(name+'.json')
        write(path,config)
        old=next(r for r in previous['rows'] if r['task']==task)
        rows.append(dict(name=name,task=task,arm=arm,endpoint=spec['endpoint'],
            seed=spec['seed_metadata_only'],pool='singleton-length-screen',stage='fixed16-development',
            configuration=str(path),outcome=str(Path(config['trials_dir'])/name/'outcome.json'),
            archive_ready_file=old.get('archive_ready_file'),phase='registered'))
    manifest=dict(registered_at=datetime.now(timezone.utc).isoformat(),tasks=protocol['tasks'],
        rows=rows,arms=ARMS,source_snapshot=str(SOURCE),max_actors_per_endpoint=4,reply_cap=80000,
        original_task_cpu_memory_and_agent_verifier_timeouts=True,
        inherited_environment_build_timeout_multiplier=10.,constructor_readback=constructors,
        formal_model_calls_at_registration=0,all_controls_fresh=True,primary_candidate=PRIMARY,
        task_selection=protocol['task_exposure'],methods=protocol['policies'],
        screening_rule=protocol['screening'],admission=protocol['admission'],
        source_protocol=str(PROTOCOL),no_automatic_confirmation=True,current255_unchanged=True,confirmation_priority=protocol['confirmation_priority'],
        scope='Historically exposed development cohort. Complete64, no early positive selection, no whole-trajectory RL law or task-gain claim.')
    write(MANIFEST,manifest)
    write(STATIC,manifest)
    return manifest


def selection(records, ready):
    bounds = {}
    for arm in ARMS:
        items = [r for r in records if r['arm']==arm]
        lower = sum(r['valid'] and r['reward']==1 for r in items)
        missing = [r['task'] for r in items if not r['valid']]
        bounds[arm] = dict(lower=lower, upper=lower+len(missing), missing_tasks=missing)
    if not ready:
        return dict(status='waiting_complete_development', candidate=None, bounds=bounds)
    candidate,native,code=bounds[PRIMARY],bounds['native_stats'],bounds['code_recipe']
    if candidate['lower']>native['upper'] and candidate['lower']>code['upper']:
        return dict(status='invariant_candidate',candidate=PRIMARY,bounds=bounds)
    impossible=candidate['upper']<=native['lower'] or candidate['upper']<=code['lower']
    return dict(status='invariant_no_candidate' if impossible else 'unresolved_missing_scores',
                candidate=None,bounds=bounds)


def analyze():
    manifest = json.loads(MANIFEST.read_text())
    records = []
    for row in manifest['rows']:
        path = Path(row['outcome'])
        outcome = json.loads(path.read_text()) if path.exists() else {}
        records.append(dict(task=row['task'], arm=row['arm'], endpoint=row['endpoint'],
            phase=outcome.get('phase','pending'), reward=outcome.get('raw_reward'),
            valid=official_score_valid(outcome), resources=outcome.get('actual_resources_verified',False),
            cleanup=outcome.get('cleanup_complete',False), billing=outcome.get('output_charge_verified',False),
            exception=(outcome.get('original_exception') or {}).get('exception_type'),
            physical_RPC=outcome.get('physical_RPC'), outcome=str(path)))
    complete = all(r['valid'] and r['resources'] and r['cleanup'] for r in records)
    attempted = all(r['phase']=='terminal' and r['resources'] and r['cleanup'] for r in records)
    missing = [r for r in records if not r['valid']]
    ready = attempted and all(r['exception']=='VerifierTimeoutError' for r in missing)
    costs = {k:sum((r['physical_RPC'] or {}).get(k,0) for r in records)
             for k in ['requests','responses','known_input_tokens','known_output_tokens']}
    result = dict(at=datetime.now(timezone.utc).isoformat(), planned=len(records),
        valid=sum(r['valid'] for r in records), complete=complete, attempts_complete=attempted,
        comparisons={a+'/'+b:paired_summary(records,a,b,False) for a,b in PAIRS}, records=records,
        selection=selection(records,ready), costs=costs,
        unknown_final_usage_requests=costs['requests']-costs['responses'],
        complete_cost_accounting=all(r['billing'] for r in records), task_gain_proven=False,
        scope='Full fixed development cohort; all partial results exploratory. No automatic goal completion or confirmation.')
    write(REPORT,result)
    return result


def previous_confirmation_priority(analysis):
    return analysis['attempts_complete'] and analysis['selection']['status']!='invariant_no_candidate'


def launch_gate(manifest):
    q=json.loads((ART/('tb21_queue_'+PREVIOUS+'.json')).read_text())
    a=json.loads((ART/('tb21_analysis_'+PREVIOUS+'.json')).read_text())
    m=json.loads((ART/('sampling_mechanism_audit_'+PREVIOUS+'.json')).read_text())
    outcomes={(r['task'],r['arm']):r for r in a['records']}
    audited={(r['task'],r['arm']):r['all_checked_consistent'] is True for r in m['static_records']}
    priority=previous_confirmation_priority(a)
    decision=select_development_candidate()
    if (decision.get('selected') and decision['selected']['tag']!=TAG) or decision['status'] in ['unresolved_scores','missing_grade_review','waiting_mechanism']:
        priority=True
    protocol=json.loads(PROTOCOL.read_text())
    integration=protocol.get('confirmation_priority_integration_complete') is True
    cpu=json.loads((ART/'singleton_length_audit_cpu_round267_20261017/result.json').read_text())
    release={};proof={};transport_dead={}
    for endpoint in sorted({r['endpoint'] for r in manifest['rows']}):
        rows=[r for r in q['rows'] if r['endpoint']==endpoint]
        key='remote148' if '109.22.128.148' in endpoint else 'local'
        path=TRANSPORT/key/'result.json'
        proof[endpoint]=json.loads(path.read_text()) if path.exists() else {}
        registration=TRANSPORT/key/'registration.json'
        transport_dead[endpoint]=registration.exists() and not process_live(json.loads(registration.read_text()).get('pid'))
        release[endpoint]=dict(previous_settled=bool(rows) and all(r['phase']=='driver_terminal'
            and not process_live(r.get('pid')) for r in rows),
            previous_cleaned=bool(rows) and all(outcomes[r['task'],r['arm']]['phase']=='terminal'
                and outcomes[r['task'],r['arm']]['resources'] and outcomes[r['task'],r['arm']]['cleanup'] for r in rows),
            previous_audited=bool(rows) and all(audited.get((r['task'],r['arm'])) for r in rows))
    eligible={e for e,r in release.items() if all(r.values()) and not priority and integration
        and cpu['complete'] is True and cpu['independent_deadline_audit_consistent'] is True
        and proof[e].get('qualified') is True and proof[e].get('actor_released') is True
        and proof[e].get('unknown_usage_requests')==0 and len(proof[e].get('records',[]))==26
        and transport_dead[e]}
    readiness=endpoints_ready(dict(rows=[r for r in manifest['rows'] if r['endpoint'] in eligible])) if eligible else {}
    own=json.loads(AUDIT.read_text()) if AUDIT.exists() else {}
    mismatch=own.get('all_checked_consistent') is False
    admission={e:e in eligible and readiness.get(e) is True and not mismatch for e in release}
    return dict(at=datetime.now(timezone.utc).isoformat(),passed=any(admission.values()),
        endpoint_admission=admission,endpoint_release=release,previous_confirmation_priority=priority,
        confirmation_priority_integration_complete=integration,cpu_audit_qualified=cpu['complete'],
        current_mechanism_mismatch=mismatch,
        scope='Per-endpoint255 actual drain/cleanup/mechanism plus frozen264 real transport required. '
              'Complete255 or earlier eligible/uncertain confirmation has priority; pause new admissions, preserve running attempts.')


def maybe_launch_local_qualification(queue,gate):
    endpoint='http://127.0.0.1:18610/v1'
    released=gate.get('endpoint_release',{}).get(endpoint)
    if (gate.get('previous_confirmation_priority') or not gate.get('confirmation_priority_integration_complete')
            or not released or not all(released.values())):
        return
    child_info=queue.setdefault('qualification_children',{})
    dest=TRANSPORT/'local'
    if endpoint in child_info or (dest/'registration.json').exists():
        return
    script=ART/'tb21_source_singleton_length_diagnostic_round265_20261017/scripts/probe_singleton_length_round265.py'
    with (ROOT/'logs/singleton_length_diagnostic_round265_local.log').open('x') as stream:
        child=subprocess.Popen([PYTHON,str(script),'--endpoint',endpoint,'--dest',str(dest)],cwd=ROOT,
            stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
    child_info[endpoint]=dict(pid=child.pid,started_at=datetime.now(timezone.utc).isoformat())


def available_capacity(endpoint,queue):
    own={r['pid'] for r in queue['rows'] if r.get('pid')}
    foreign=sum(r['slots'] for r in snapshot()['reservations']
        if r['endpoint']==canonical_endpoint(endpoint) and r['owner_pid'] not in own)
    return max(0,4-foreign)


def schedule(resume=False):
    manifest = prepare()
    if QUEUE.exists():
        queue = json.loads(QUEUE.read_text())
        assert resume and not process_live(queue['pid'])
    else:
        queue = dict(rows=manifest['rows'])
    queue.update(pid=os.getpid(), phase='waiting_previous_study_and_real_transport')
    while True:
        for row in queue['rows']:
            if row['phase']=='driver_started' and not process_live(row['pid']):
                row['phase']='driver_terminal'
        gate = json.loads(GATE.read_text()) if GATE.exists() else {}
        queue['previous_confirmation_pause_acknowledged'] = gate.get('previous_confirmation_priority') is True
        maybe_launch_local_qualification(queue,gate)
        if gate.get('previous_positive') and all(r['phase']=='registered' for r in queue['rows']):
            queue['phase']='not_started_previous_positive'
            write(QUEUE,queue)
            write(STATE,dict(pid=os.getpid(),phase=queue['phase'],at=datetime.now(timezone.utc).isoformat()))
            return
        if gate.get('passed'):
            queue['phase']='running_fixed_phase_screen16'
            for endpoint in sorted({r['endpoint'] for r in queue['rows']}):
                if not gate.get('endpoint_admission',{}).get(endpoint):
                    continue
                active = sum(r['phase']=='driver_started' and r['endpoint']==endpoint for r in queue['rows'])
                capacity=available_capacity(endpoint,queue)
                for row in queue['rows']:
                    if active>=capacity:
                        break
                    if row['endpoint']!=endpoint or row['phase']!='registered':
                        continue
                    if row.get('archive_ready_file') and not Path(row['archive_ready_file']).exists():
                        continue
                    with (ROOT/'logs'/(row['name']+'.log')).open('x') as stream:
                        child = subprocess.Popen([PYTHON,str(SOURCE/'scripts'/Path(__file__).name),'--trial',row['name']],
                            cwd=SOURCE,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
                    row.update(phase='driver_started',pid=child.pid)
                    active += 1
        queue['at']=datetime.now(timezone.utc).isoformat()
        write(QUEUE,queue)
        result=analyze()
        write(STATE,dict(pid=os.getpid(),phase=queue['phase'],at=queue['at'],valid=result['valid'],planned=64))
        if all(r['phase']=='driver_terminal' for r in queue['rows']):
            queue['phase']='terminal'
            write(QUEUE,queue)
            write(STATE,dict(pid=os.getpid(),phase='development_finished_pending_goal_audit',at=queue['at']))
            return
        time.sleep(30)


def watch():
    sys.path[:0]=[str(SOURCE),str(ROOT),'/cpfs01/pnx/terminal-bench-2-1']
    from scripts.audit_singleton_length_round267 import audit_trial
    manifest=json.loads(MANIFEST.read_text())
    cached={}
    while True:
        analysis=json.loads(REPORT.read_text())
        for row in manifest['rows']:
            path=Path(row['outcome'])
            if row['name']not in cached and path.exists() and json.loads(path.read_text()).get('phase')=='terminal':
                cached[row['name']]=dict(task=row['task'],**audit_trial(path.parent,row['arm']))
        checks=[r['all_checked_consistent']is True for r in cached.values()]
        write(AUDIT,dict(at=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),
            terminal_checked=len(checks),all_checked_consistent=all(checks)if checks else None,
            static_records=list(cached.values()),phase_records=[],costs=analysis['costs'],
            unknown_final_usage_requests=analysis['unknown_final_usage_requests'],task_gain_proven=False,
            scope='Independent public signal, actual request, density and charge only. Outcomes remain original.'))
        write(GATE,launch_gate(manifest))
        if QUEUE.exists():
            queue=json.loads(QUEUE.read_text())
            if queue['phase']in ['terminal','not_started_previous_positive']and not process_live(queue['pid']):
                return
        time.sleep(45)


async def trial(name):
    sys.path[:0]=[str(SOURCE),str(ROOT),'/cpfs01/pnx/terminal-bench-2-1']
    from power_agent.publication_trace_round186 import install_final_only_publication_dump
    install_final_only_publication_dump()
    from scripts import tb21_two_machine_round68 as driver
    driver.SOURCE,driver.MANIFEST=SOURCE,MANIFEST
    await driver.trial(name)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--prepare',action='store_true')
    parser.add_argument('--schedule',action='store_true')
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--watch',action='store_true')
    parser.add_argument('--analyze',action='store_true')
    parser.add_argument('--gate',action='store_true')
    parser.add_argument('--trial')
    args=parser.parse_args()
    if args.prepare:
        print(json.dumps(dict(trials=len(prepare()['rows']),model_calls=0)))
        analyze()
    elif args.gate:
        print(json.dumps(launch_gate(prepare())))
    elif args.schedule or args.resume:
        schedule(args.resume)
    elif args.watch:
        watch()
    elif args.analyze:
        print(json.dumps(analyze()))
    elif args.trial:
        asyncio.run(trial(args.trial))
