"""Fixed16-task phase-policy development, gated on the previous full study."""
import argparse
import asyncio
from contextlib import redirect_stdout
from datetime import datetime, timezone
import io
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
TAG = 'qwen35_phase_sampling_round192_20261016'
SOURCE = ART/('tb21_source_'+TAG)
MANIFEST = ART/('tb21_manifest_'+TAG+'.json')
STATIC = ART/('tb21_static_manifest_'+TAG+'.json')
QUEUE = ART/('tb21_queue_'+TAG+'.json')
REPORT = ART/('tb21_analysis_'+TAG+'.json')
AUDIT = ART/('sampling_mechanism_audit_'+TAG+'.json')
GATE = ART/'phase_sampling_start_gate_round192_20261016.json'
STATE = ART/'phase_sampling_pipeline_round192_20261016.json'
PYTHON = '/cpfs01/pnx/miniconda3/envs/tb2.1/bin/python'
ARMS = ['native_stats', 'code_recipe', 'phase_recipe', 'split_general_control']
CANDIDATES = ['phase_recipe', 'split_general_control']
PAIRS = [(a,b) for a in CANDIDATES for b in ['native_stats','code_recipe']]+[('phase_recipe','split_general_control')]
PREVIOUS = 'qwen35_sampling_confirmation_round171_20261016'
TRANSPORT = ART/'phase_recipe_transport_round189_20261016/real/result.json'


def prepare():
    if MANIFEST.exists():
        return json.loads(MANIFEST.read_text())
    from dotenv import load_dotenv
    from harbor.models.trial.config import TrialConfig
    from power_agent.code_recipe_sampling_round157 import CodeRecipeAgent
    from power_agent.phase_recipe_round188 import PhaseRecipeAgent
    from scripts.phase_trial_trace_round190 import instrument_driver
    load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env')
    previous = json.loads((ART/('tb21_manifest_'+PREVIOUS+'.json')).read_text())
    development = json.loads((ART/'tb21_manifest_qwen35_two_endpoint_sampling_round162_20261016.json').read_text())
    shutil.copytree(previous['source_snapshot'], SOURCE, ignore=shutil.ignore_patterns('__pycache__'))
    copies = ['power_agent/phase_recipe_round188.py', 'power_agent/code_recipe_sampling_round157.py',
              'scripts/audit_phase_recipe_round188.py',
              'scripts/phase_trial_trace_round190.py', 'scripts/tb21_phase_sampling_round192.py']
    for name in copies:
        shutil.copyfile(ROOT/name, SOURCE/name)
    for filename in ['phase_recipe_round188.py','code_recipe_sampling_round157.py']:
        assert (SOURCE/'power_agent'/filename).read_bytes() == (
            ART/'phase_recipe_round188_20261016/source'/filename).read_bytes()
    driver = SOURCE/'scripts/tb21_two_machine_round68.py'
    patched = instrument_driver(driver.read_text())
    compile(patched, str(driver), 'exec')
    driver.write_text(patched)
    configs = ART/('tb21_configs_'+TAG)
    configs.mkdir(exist_ok=True)
    rows, constructors = [], []
    for index, task in enumerate(development['tasks']):
        original = next(r for r in development['rows'] if r['task']==task and r['arm']=='native_stats')
        order = ARMS[index%4:]+ARMS[:index%4]
        for arm in order:
            config = json.loads(Path(original['configuration']).read_text())
            name = f'tb21-{arm}-{task}-{TAG}'
            config.update(trial_name=name, trials_dir=str(ART/('tb21_trials_'+TAG)))
            phase = arm in CANDIDATES
            config['agent'].update(name='single-path-'+arm, concurrency_group=name,
                import_path=('power_agent.phase_recipe_round188:PhaseRecipeAgent' if phase else
                             'power_agent.code_recipe_sampling_round157:CodeRecipeAgent'))
            kwargs = config['agent']['kwargs']
            kwargs.update(experiment_arm=arm, api_base=original['endpoint'],
                repair_index_path=str(SOURCE/'repair_memory.json'),
                experience_index_path=str(SOURCE/'compiled_training_experience.json'))
            assert kwargs['llm_kwargs']['max_tokens']==80000
            TrialConfig.model_validate(config)
            if index==0:
                cls = PhaseRecipeAgent if phase else CodeRecipeAgent
                agent = cls(model_name=config['agent']['model_name'], logs_dir=configs, **kwargs)
                assert agent._llm.max_tokens==80000 and not agent._llm.full_action_mh
                constructors.append(dict(arm=arm, reply_cap=agent._llm.max_tokens,
                    phase_action_code=getattr(agent._llm,'phase_action_code',None)))
                asyncio.run(agent._llm._client.aclose())
            path = configs/(name+'.json')
            write(path, config)
            rows.append(dict(name=name, task=task, arm=arm, endpoint=original['endpoint'],
                seed=original['seed'], pool='phase-screen', stage='fixed16-development',
                configuration=str(path), outcome=str(Path(config['trials_dir'])/name/'outcome.json'),
                archive_ready_file=original.get('archive_ready_file'), phase='registered'))
    manifest = dict(registered_at=datetime.now(timezone.utc).isoformat(), tasks=development['tasks'],
        rows=rows, arms=ARMS, source_snapshot=str(SOURCE), max_actors_per_endpoint=4,
        reply_cap=80000, original_resources_and_timeouts=True, constructor_readback=constructors,
        formal_model_calls_at_registration=0, all_controls_fresh=True,
        task_selection='All pre-existing16 development tasks and their same endpoint assignment; historically exposed, no task selection from current67 confirmation grades.',
        method_selection='Two candidates fixed by round188 natural-boundary design; no parameter changes after its registration.',
        methods=dict(native_stats='T1/p1/k-1/presence0, original single request',
            code_recipe='T.6/p.95/k20/presence0, original single request',
            phase_recipe='T1/presence1.5 thinking until naturally sampled248069, then T.6/presence0 actions; p.95/k20 both stages',
            split_general_control='Same natural two-request boundary, T1/presence1.5 in both stages; p.95/k20'),
        single_path='All generated tokens retained, same prefix, combined prior+stage tokens at most80000. No forced thought end, alternate candidates, critics or verifier-guided output selection.',
        presence_scope='Server output-token presence state resets at each stage request in both phase arms.',
        code_parent_metadata='Frozen round188 parent includes accurate final-state presence and per-call-parameter metadata. Generation policy is unchanged; previous134 source remains untouched.',
        screening_rule='Complete all64 attempts. A candidate must strictly beat both fresh native and code on common16-task success counts. Rank by success count, tie phase_recipe first. Unknown grades remainNone; select only if same winner for every assignment, otherwise unresolved. Screening is exploratory, not goal completion.',
        required_before_launch=['Previous134 attempt/resource/cleanup and mechanism audit complete, previous positive-effect criteria fail',
            'Round189 real two-endpoint two-arm transport complete and qualified', 'Same checkpoint endpoints ready'],
        ablation='Phase/split-general comparison attributes action-stage parameter change only if supported; beating native/code alone does not establish that attribution.',
        no_automatic_confirmation=True, current134_unchanged=True,
        scope='A new frozen development study. Any promising policy needs separately preregistered fresh confirmation with exposure/search history disclosed.')
    write(MANIFEST, manifest)
    write(STATIC, dict(manifest, rows=[r for r in rows if r['arm'] not in CANDIDATES]))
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
    control_upper = max(bounds[a]['upper'] for a in ['native_stats','code_recipe'])
    control_lower = max(bounds[a]['lower'] for a in ['native_stats','code_recipe'])
    for rank, arm in enumerate(CANDIDATES):
        b = bounds[arm]
        if b['lower']>control_upper and all(b['lower']>=bounds[other]['upper']+int(j<rank)
                for j,other in enumerate(CANDIDATES) if other!=arm):
            return dict(status='invariant_candidate', candidate=arm, bounds=bounds)
    return dict(status='invariant_no_candidate' if all(bounds[a]['upper']<=control_lower for a in CANDIDATES)
                else 'unresolved_missing_scores', candidate=None, bounds=bounds)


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


def launch_gate(manifest):
    previous_q = json.loads((ART/('tb21_queue_'+PREVIOUS+'.json')).read_text())
    previous_a = json.loads((ART/('tb21_analysis_'+PREVIOUS+'.json')).read_text())
    previous_m = json.loads((ART/('sampling_mechanism_audit_'+PREVIOUS+'.json')).read_text())
    settled = (previous_q['phase']=='terminal' and not process_live(previous_q['pid'])
               and all(not process_live(r.get('pid')) for r in previous_q['rows']))
    audited = previous_m['terminal_checked']==previous_a['planned'] and previous_m['all_checked_consistent'] is True
    proof = json.loads(TRANSPORT.read_text()) if TRANSPORT.exists() else {}
    real_ok = (proof.get('complete') is True and proof.get('offline') is False
               and proof.get('transport_qualified') is True and proof.get('all_wire_audits_consistent') is True)
    positive = settled and previous_a['registered_statistical_criteria_met']
    review_path = ART/'sampling_confirmation_negative_closure_round193_20261017.json'
    review = json.loads(review_path.read_text()) if review_path.exists() else {}
    negative_review = (review.get('conclusion')=='cannot_show_registered_positive_gain'
        and review.get('analysis_at')==previous_a.get('at')
        and review.get('all_attempts_resources_cleanup_complete') is True
        and review.get('mechanism_checked')==previous_a['planned']
        and review.get('all_mechanism_checks_consistent') is True
        and review.get('optimistic_remaining_grades_cannot_pass') is True)
    complete = (settled and audited and (previous_a['evidence_finalizable'] or negative_review)
                and proof.get('complete',False))
    eligible = complete and not positive and real_ok
    ready = endpoints_ready(manifest) if eligible else {}
    current = json.loads(AUDIT.read_text()) if AUDIT.exists() else {}
    mismatch = current.get('all_checked_consistent') is False
    return dict(at=datetime.now(timezone.utc).isoformat(), complete=complete,
        passed=bool(eligible and all(ready.values()) and not mismatch), previous_settled=settled,
        previous_audited=audited, previous_positive=bool(positive), real_transport_qualified=real_ok,
        reviewed_negative_closure=negative_review,
        endpoints_ready=ready, current_mechanism_mismatch=mismatch,
        scope='Admission gate only, not a task-gain claim; live actors are never interrupted by this gate.')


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
    from scripts.audit_code_recipe_round158 import main as audit_static
    from scripts.phase_trial_trace_round190 import audit_phase_trial
    manifest=json.loads(MANIFEST.read_text())
    cached={}
    static_previous=-1
    static_result=dict(records=[])
    while True:
        analysis=json.loads(REPORT.read_text())
        terminal=[]
        for row in manifest['rows']:
            path=Path(row['outcome'])
            outcome=json.loads(path.read_text()) if path.exists() else {}
            if outcome.get('phase')=='terminal':
                terminal.append(row)
                if row['arm'] in CANDIDATES and row['name'] not in cached:
                    check=audit_phase_trial(path.parent,action_code=row['arm']=='phase_recipe')
                    cached[row['name']]=dict(task=row['task'],arm=row['arm'],**check)
        static_count=sum(r['arm'] not in CANDIDATES for r in terminal)
        if static_count!=static_previous:
            with redirect_stdout(io.StringIO()):
                static_result=audit_static(STATIC,analysis,ART/('sampling_static_audit_'+TAG+'.json'))
            static_previous=static_count
        checks=[not r['errors'] for r in static_result['records']]+[
            r['all_published_checks_consistent'] is True for r in cached.values()]
        write(AUDIT,dict(at=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),
            terminal_checked=len(checks),all_checked_consistent=all(checks) if checks else None,
            static_records=static_result['records'],phase_records=list(cached.values()),
            costs=analysis['costs'],unknown_final_usage_requests=analysis['unknown_final_usage_requests'],
            task_gain_proven=False,scope='Transport/path/density only. Original outcomes/resources/cleanup remain separate.'))
        write(GATE,launch_gate(manifest))
        if QUEUE.exists():
            queue=json.loads(QUEUE.read_text())
            if queue['phase'] in ['terminal','not_started_previous_positive'] and not process_live(queue['pid']):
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
