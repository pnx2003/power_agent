"""Public-screen feedback development with fresh controls and endpoint admission."""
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
from scripts.shared_endpoint_actor_reservations import process_live
from scripts.tb21_full80k_round84 import official_score_valid
from scripts.tb21_grounded_repair_round73 import write
from scripts.sampling_confirmation_round171 import paired_summary, endpoints_ready

ART = ROOT/'artifacts'
TAG = 'qwen35_screen_feedback_screen_round206_20261017'
SOURCE = ART/('tb21_source_'+TAG)
MANIFEST = ART/('tb21_manifest_'+TAG+'.json')
STATIC = ART/('tb21_static_manifest_'+TAG+'.json')
QUEUE = ART/('tb21_queue_'+TAG+'.json')
REPORT = ART/('tb21_analysis_'+TAG+'.json')
AUDIT = ART/('sampling_mechanism_audit_'+TAG+'.json')
GATE = ART/'screen_feedback_start_gate_round206_20261017.json'
STATE = ART/'screen_feedback_pipeline_round206_20261017.json'
PYTHON = '/cpfs01/pnx/miniconda3/envs/tb2.1/bin/python'
PRIMARY = 'screen_feedback_recipe'
ARMS = ['native_stats', 'code_recipe', 'general_recipe', PRIMARY]
PAIRS = [(PRIMARY,b) for b in ['native_stats','code_recipe','general_recipe']]+[('general_recipe','native_stats')]
PREVIOUS = 'qwen35_native_thought_screen_round198_20261017'
TRANSPORT = ART/'screen_feedback_transport_round206_20261017/endpoint_qualification.json'
PROTOCOL = ART/'screen_feedback_protocol_round206_20261017/protocol.json'


def prepare():
    if MANIFEST.exists():
        return json.loads(MANIFEST.read_text())
    from dotenv import load_dotenv
    from harbor.models.trial.config import TrialConfig
    from power_agent.code_recipe_sampling_round157 import CodeRecipeAgent
    from power_agent.feedback_recipe_round161 import FeedbackRecipeAgent
    from power_agent.screen_feedback_recipe_round167 import ScreenFeedbackRecipeAgent
    from scripts.audit_screen_feedback_round206 import instrument_driver
    load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env')
    protocol = json.loads(PROTOCOL.read_text())
    assert protocol['name']==TAG and protocol['primary_candidate']==PRIMARY
    previous = json.loads((ART/('tb21_manifest_'+PREVIOUS+'.json')).read_text())
    shutil.copytree(previous['source_snapshot'], SOURCE, ignore=shutil.ignore_patterns('__pycache__'))
    for source in protocol['sources']:
        current, frozen = Path(source['path']), Path(source['snapshot'])
        assert current.read_bytes()==frozen.read_bytes()
        shutil.copyfile(frozen, SOURCE/current)
    for relative in ['scripts/audit_screen_feedback_round206.py','scripts/tb21_screen_feedback_screen_round206.py']:
        shutil.copyfile(ROOT/relative, SOURCE/relative)
    driver=SOURCE/'scripts/tb21_two_machine_round68.py'
    traced=instrument_driver(driver.read_text())
    compile(traced,str(driver),'exec')
    driver.write_text(traced)
    configs=ART/('tb21_configs_'+TAG)
    configs.mkdir(exist_ok=True)
    classes=dict(native_stats=CodeRecipeAgent,code_recipe=CodeRecipeAgent,
                 general_recipe=FeedbackRecipeAgent,screen_feedback_recipe=ScreenFeedbackRecipeAgent)
    imports=dict(native_stats='power_agent.code_recipe_sampling_round157:CodeRecipeAgent',
        code_recipe='power_agent.code_recipe_sampling_round157:CodeRecipeAgent',
        general_recipe='power_agent.feedback_recipe_round161:FeedbackRecipeAgent',
        screen_feedback_recipe='power_agent.screen_feedback_recipe_round167:ScreenFeedbackRecipeAgent')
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
            seed=spec['seed_metadata_only'],pool='screen-feedback',stage='fixed16-development',
            configuration=str(path),outcome=str(Path(config['trials_dir'])/name/'outcome.json'),
            archive_ready_file=old.get('archive_ready_file'),phase='registered'))
    manifest=dict(registered_at=datetime.now(timezone.utc).isoformat(),tasks=protocol['tasks'],
        rows=rows,arms=ARMS,source_snapshot=str(SOURCE),max_actors_per_endpoint=4,reply_cap=80000,
        original_task_cpu_memory_and_agent_verifier_timeouts=True,
        inherited_environment_build_timeout_multiplier=10.,constructor_readback=constructors,
        formal_model_calls_at_registration=0,all_controls_fresh=True,primary_candidate=PRIMARY,
        task_selection=protocol['exposure'],methods=protocol['policies'],
        screening_rule=protocol['selection'],admission=protocol['admission'],
        source_protocol=str(PROTOCOL),no_automatic_confirmation=True,current198_unchanged=True,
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


def previous_candidate_impossible(bounds):
    candidate=bounds['native_thought_precise_action']
    return (candidate['upper']<=bounds['native_stats']['lower']
            or candidate['upper']<bounds['code_recipe']['lower'])


def launch_gate(manifest):
    previous_q=json.loads((ART/('tb21_queue_'+PREVIOUS+'.json')).read_text())
    previous_a=json.loads((ART/('tb21_analysis_'+PREVIOUS+'.json')).read_text())
    previous_m=json.loads((ART/('sampling_mechanism_audit_'+PREVIOUS+'.json')).read_text())
    impossible=previous_candidate_impossible(previous_a['selection']['bounds'])
    positive=previous_a['selection']['status']=='invariant_candidate'
    results={(r['task'],r['arm']):r for r in previous_a['records']}
    audited={(r['task'],r['arm']):not r['errors'] for r in previous_m['static_records']}
    audited.update({(r['task'],r['arm']):r['all_published_checks_consistent'] is True
                    for r in previous_m['phase_records']})
    proof=json.loads(TRANSPORT.read_text()) if TRANSPORT.exists() else {}
    endpoints=sorted({r['endpoint']for r in manifest['rows']})
    release={}
    for endpoint in endpoints:
        rows=[r for r in previous_q['rows'] if r['endpoint']==endpoint]
        release[endpoint]=dict(
            previous_settled=bool(rows) and all(r['phase']=='driver_terminal' and not process_live(r.get('pid'))for r in rows),
            previous_cleaned=bool(rows) and all(results[(r['task'],r['arm'])]['phase']=='terminal'
                and results[(r['task'],r['arm'])]['resources'] and results[(r['task'],r['arm'])]['cleanup']for r in rows),
            previous_audited=bool(rows) and all(audited.get((r['task'],r['arm']))is True for r in rows),
            real_transport_qualified=proof.get(endpoint,{}).get('qualified')is True
                and proof[endpoint].get('offline')is False
                and proof[endpoint].get('signal_wire_densities_and_charge_consistent')is True
                and proof[endpoint].get('diagnostic_actor_released')is True)
    eligible={e for e,r in release.items() if all(r.values())and impossible and not positive}
    ready=endpoints_ready(dict(rows=[r for r in manifest['rows']if r['endpoint']in eligible]))if eligible else {}
    current=json.loads(AUDIT.read_text())if AUDIT.exists()else {}
    mismatch=current.get('all_checked_consistent')is False
    admission={e:e in eligible and ready.get(e)is True and not mismatch for e in endpoints}
    return dict(at=datetime.now(timezone.utc).isoformat(),complete=all(all(r.values())for r in release.values()),
        passed=any(admission.values()),endpoint_admission=admission,endpoint_release=release,
        previous_positive=positive,previous_no_candidate_under_favorable_bounds=impossible,
        endpoints_ready=ready,current_mechanism_mismatch=mismatch,
        scope='Admission only. Existing current198 workers are never interrupted; each endpoint first drains completely.')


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
                for row in queue['rows']:
                    if active>=4:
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
    from scripts.audit_screen_feedback_round206 import audit_trial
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
    parser.add_argument('--trial')
    args=parser.parse_args()
    if args.prepare:
        print(json.dumps(dict(trials=len(prepare()['rows']),model_calls=0)))
        analyze()
    elif args.schedule or args.resume:
        schedule(args.resume)
    elif args.watch:
        watch()
    elif args.analyze:
        print(json.dumps(analyze()))
    elif args.trial:
        asyncio.run(trial(args.trial))
