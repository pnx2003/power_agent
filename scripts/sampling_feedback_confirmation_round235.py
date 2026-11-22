"""Fresh67 feedback confirmation, prepared only after the frozen development screen."""
import argparse
import asyncio
from datetime import datetime, timezone
import json
import subprocess
import shutil
import sys
import time
from pathlib import Path

ROOT = Path('/cpfs01/pnx/power_agent')
sys.path[:0] = [str(ROOT), '/cpfs01/pnx/terminal-bench-2-1']
from scripts.shared_endpoint_actor_reservations import process_live, snapshot, canonical_endpoint
from scripts.tb21_full80k_round84 import official_score_valid
from scripts.tb21_grounded_repair_round73 import write
from scripts.sampling_confirmation_round171 import paired_summary, adverse_paired_summary, endpoints_ready

ART = ROOT/'artifacts'
TAG = 'qwen35_feedback_confirmation_round235_20261017'
SOURCE = ART/('tb21_source_'+TAG)
MANIFEST = ART/('tb21_manifest_'+TAG+'.json')
QUEUE = ART/('tb21_queue_'+TAG+'.json')
REPORT = ART/('tb21_analysis_'+TAG+'.json')
AUDIT = ART/('sampling_mechanism_audit_'+TAG+'.json')
STATE = ART/'sampling_feedback_confirmation_state_round235_20261017.json'
PROTOCOL = ART/'sampling_feedback_confirmation_protocol_round235_20261017.json'
FROZEN_HELPERS = ART/'sampling_feedback_confirmation_protocol_round235_20261017/source'
PYTHON = '/cpfs01/pnx/miniconda3/envs/tb2.1/bin/python'
SCREENS = [
    ('qwen35_screen_feedback_screen_round206_20261017','screen_feedback_recipe'),
    ('qwen35_native_feedback_screen_round215_20261017','native_screen_feedback_recipe'),
    ('qwen35_native_public_progress_screen_round226_20261017','native_public_progress'),
    ('qwen35_length_thought_screen_round255_20261017','length_thought_native'),
    ('qwen35_singleton_length_screen_round269_20261017','singleton_length_thought_native')]


def screen_evidence(tag, primary):
    paths=[ART/('tb21_'+kind+'_'+tag+'.json') for kind in ['analysis','manifest','queue']]
    if not all(p.exists() for p in paths) or not (ART/('sampling_mechanism_audit_'+tag+'.json')).exists():
        return dict(status='waiting_development',tag=tag)
    analysis = json.loads((ART/('tb21_analysis_'+tag+'.json')).read_text())
    manifest = json.loads((ART/('tb21_manifest_'+tag+'.json')).read_text())
    queue = json.loads((ART/('tb21_queue_'+tag+'.json')).read_text())
    audit = json.loads((ART/('sampling_mechanism_audit_'+tag+'.json')).read_text())
    if not analysis['attempts_complete'] or any(process_live(r.get('pid')) for r in queue['rows']):
        return dict(status='waiting_development', tag=tag)
    if audit['terminal_checked'] != 64 or audit['all_checked_consistent'] is not True:
        return dict(status='waiting_mechanism', tag=tag)
    records = analysis['records']
    assert len(records)==64 and len(manifest['tasks'])==16
    assert all(r['phase']=='terminal' and r['resources'] and r['cleanup'] for r in records)
    if any(not r['valid'] and r.get('exception')!='VerifierTimeoutError' for r in records):
        return dict(status='missing_grade_review', tag=tag)
    bounds = {}
    for arm in [primary,'native_stats','code_recipe']:
        items = [r for r in records if r['arm']==arm]
        assert len(items)==16 and {r['task'] for r in items}==set(manifest['tasks'])
        lower = sum(r['valid'] and r['reward']==1 for r in items)
        bounds[arm] = dict(lower=lower, upper=lower+sum(not r['valid'] for r in items))
    c,n,k = [bounds[a] for a in [primary,'native_stats','code_recipe']]
    eligible = c['lower']>n['upper'] and c['lower']>k['upper']
    impossible = c['upper']<=n['lower'] or c['upper']<=k['lower']
    return dict(status='eligible' if eligible else 'negative' if impossible else 'unresolved_scores',
        tag=tag, candidate=primary if eligible else None, bounds=bounds,
        adverse_net_versus_native=c['lower']-n['upper'], source_snapshot=manifest['source_snapshot'])


def select_development_candidate():
    prior = [screen_evidence(*spec) for spec in SCREENS[:2]]
    if any(r['status'] not in ['eligible','negative'] for r in prior):
        return dict(status='waiting_prior_screens', selected=None, evidence=prior)
    eligible = [r for r in prior if r['status']=='eligible']
    if eligible:
        selected = max(eligible, key=lambda r:(r['adverse_net_versus_native'],r['tag']==SCREENS[1][0]))
        return dict(status='eligible_prior_candidate', selected=selected, evidence=prior)
    new = screen_evidence(*SCREENS[2])
    if new['status']!='negative':
        return dict(status='eligible_progress_candidate' if new['status']=='eligible' else new['status'],
                    selected=new if new['status']=='eligible' else None,evidence=prior+[new])
    length=screen_evidence(*SCREENS[3])
    if length['status']!='negative':
        return dict(status='eligible_length_candidate' if length['status']=='eligible' else length['status'],
                    selected=length if length['status']=='eligible' else None,evidence=prior+[new,length])
    singleton=screen_evidence(*SCREENS[4])
    return dict(status='eligible_singleton_candidate' if singleton['status']=='eligible' else singleton['status'],
                selected=singleton if singleton['status']=='eligible' else None,evidence=prior+[new,length,singleton])


def prepare_selected():
    decision = select_development_candidate()
    selected = decision['selected']
    if selected is None:
        result = dict(at=datetime.now(timezone.utc).isoformat(),prepared=False,decision=decision,
                      confirmation_model_calls=0,confirmation_environment_calls=0)
        write(STATE,result)
        return result
    if MANIFEST.exists():
        existing = json.loads(MANIFEST.read_text())
        assert existing['candidate']==selected['candidate']
        return dict(prepared=True,manifest=str(MANIFEST),existing=True)
    from harbor.models.trial.config import TrialConfig
    from scripts.audit_native_public_progress_round225 import instrument_driver
    protocol = json.loads(PROTOCOL.read_text())
    development = json.loads((ART/('tb21_manifest_'+selected['tag']+'.json')).read_text())
    original = json.loads((ROOT/protocol['source_original89']).read_text())
    assert len(protocol['tasks'])==67 and not set(protocol['tasks'])&set(development['tasks'])
    shutil.copytree(selected['source_snapshot'],SOURCE,ignore=shutil.ignore_patterns('__pycache__'))
    for filename in [Path(__file__).name,'audit_native_public_progress_round225.py',
                     'sampling_confirmation_round171.py']:
        assert (ROOT/'scripts'/filename).read_bytes()==(FROZEN_HELPERS/filename).read_bytes()
        shutil.copyfile(FROZEN_HELPERS/filename,SOURCE/'scripts'/filename)
    driver = SOURCE/'scripts/tb21_two_machine_round68.py'
    text = driver.read_text()
    if 'native_public_progress_requests_round225.jsonl' not in text:
        text = instrument_driver(text)
    assert text.count('native_public_progress_requests_round225.jsonl')==1
    driver.write_text(text)
    rows = []
    arms = [selected['candidate'],'native_stats','code_recipe']
    configs = ART/('tb21_configs_'+TAG)
    configs.mkdir(exist_ok=True)
    for index,item in enumerate(protocol['endpoint_assignment']):
        task,endpoint = item['task'],item['endpoint']
        original_row = next(r for r in original['rows'] if r['task']==task)
        original_config = json.loads(Path(original_row['configuration']).read_text())
        public = SOURCE/'task_public_inputs'/task
        public.mkdir(parents=True,exist_ok=True)
        for name in ['instruction.md','task.toml']:
            shutil.copyfile(Path(original_config['task']['path'])/name,public/name)
        for arm in arms[index%3:]+arms[:index%3]:
            config = json.loads(json.dumps(original_config))
            implementation = next(r for r in development['rows'] if r['arm']==arm)
            implementation_config = json.loads(Path(implementation['configuration']).read_text())
            original_kwargs = config['agent']['kwargs']
            implementation_kwargs = implementation_config['agent']['kwargs']
            task_specific = {'experiment_arm','api_base','sampling_budget_sec',
                             'sampling_boundary_reserve_sec','llm_kwargs',
                             'experience_index_path','repair_index_path'}
            assert all(original_kwargs.get(k)==implementation_kwargs.get(k)
                       for k in set(original_kwargs)|set(implementation_kwargs) if k not in task_specific)
            assert {k:v for k,v in original_kwargs['llm_kwargs'].items() if k!='request_timeout_sec'} == {
                k:v for k,v in implementation_kwargs['llm_kwargs'].items() if k!='request_timeout_sec'}
            name = f'tb21-{arm}-{task}-{TAG}'
            config.update(trial_name=name,trials_dir=str(ART/('tb21_trials_'+TAG)))
            config['agent'].update(name='confirmation-'+arm,concurrency_group=name,
                import_path=implementation_config['agent']['import_path'])
            config['agent']['kwargs'].update(experiment_arm=arm,api_base=endpoint,
                repair_index_path=str(SOURCE/'repair_memory.json'),
                experience_index_path=str(SOURCE/'compiled_training_experience.json'))
            assert config['agent']['kwargs']['llm_kwargs']['max_tokens']==80000
            assert config['environment_build_timeout_multiplier']==10.
            TrialConfig.model_validate(config)
            path = configs/(name+'.json')
            write(path,config)
            rows.append(dict(name=name,task=task,arm=arm,endpoint=endpoint,seed=original_row['seed'],
                pool='sampling-confirmation',stage='fresh67-feedback-confirmation',configuration=str(path),
                outcome=str(Path(config['trials_dir'])/name/'outcome.json'),
                archive_ready_file=original_row.get('archive_ready_file'),phase='registered'))
    assert len(rows)==201
    manifest = dict(registered_at=datetime.now(timezone.utc).isoformat(),candidate=selected['candidate'],
        development_tag=selected['tag'],arms=arms,tasks=protocol['tasks'],rows=rows,
        source_snapshot=str(SOURCE),selection_evidence=decision,protocol=str(PROTOCOL),
        max_actors_per_endpoint=4,reply_cap=80000,original_resources_and_timeouts=True,
        inherited_environment_build_timeout_multiplier=10.,confirmation_model_calls_at_registration=0,
        scope='Fresh201 simultaneous runs,67 tasks disjoint from16 development but historically exposed. '
              'No online official-grade selection; unchanged paired statistical criteria versus both references.')
    write(MANIFEST,manifest)
    analyze()
    return dict(prepared=True,manifest=str(MANIFEST),candidate=selected['candidate'],formal_calls=0)


def analyze():
    manifest = json.loads(MANIFEST.read_text())
    records = []
    for row in manifest['rows']:
        path = Path(row['outcome'])
        outcome = json.loads(path.read_text()) if path.exists() else {}
        records.append(dict(task=row['task'], arm=row['arm'], endpoint=row['endpoint'], outcome=str(path),
            valid=official_score_valid(outcome), reward=outcome.get('raw_reward'),
            resources=outcome.get('actual_resources_verified', False), cleanup=outcome.get('cleanup_complete', False),
            billing=outcome.get('output_charge_verified', False), phase=outcome.get('phase', 'pending'),
            physical_RPC=outcome.get('physical_RPC')))
    complete = all(r['valid'] and r['resources'] and r['cleanup'] for r in records)
    attempts_complete = all(r['phase'] == 'terminal' and r['resources'] and r['cleanup'] for r in records)
    missing = [r for r in records if not r['valid']]
    missing_are_timeouts = attempts_complete and all(
        (json.loads(Path(r['outcome']).read_text()).get('original_exception') or {}).get('exception_type') == 'VerifierTimeoutError'
        for r in missing)
    finalizable = complete or missing_are_timeouts
    candidate = manifest['candidate']
    comparisons = {reference: paired_summary(records, candidate, reference, complete)
                   for reference in manifest['arms'] if reference != candidate}
    conservative = {reference: adverse_paired_summary(records, candidate, reference, finalizable)
                    for reference in manifest['arms'] if reference != candidate} if attempts_complete else {}
    evidence = comparisons if complete else conservative
    def passes(summary):
        return (summary['net_successes'] > 0 and summary['exact_pvalue'] < .05
                and summary['task_bootstrap_95'] is not None and summary['task_bootstrap_95'][0] > 0
                and all(x['net_successes'] >= 0 for x in summary['by_endpoint'].values()))
    meets = finalizable and passes(evidence['native_stats']) and (candidate == 'code_recipe' or passes(evidence['code_recipe']))
    costs = {k:sum((r['physical_RPC'] or {}).get(k, 0) for r in records)
             for k in ['requests','responses','known_input_tokens','known_output_tokens']}
    result = dict(at=datetime.now(timezone.utc).isoformat(), planned=len(records), valid=sum(r['valid'] for r in records),
        candidate=candidate, complete=complete, comparisons=comparisons, records=records, costs=costs,
        attempts_complete=attempts_complete, evidence_finalizable=finalizable,
        conservative_comparisons=conservative, unresolved_official_grades=len(missing),
        evidence_mode='complete_official_scores' if complete else 'adverse_missing_grade_bound' if finalizable else 'incomplete',
        complete_cost_accounting=all(r['billing'] for r in records),
        unknown_final_usage_requests=costs['requests']-costs['responses'],
        registered_statistical_criteria_met=meets, task_gain_proven=False,
        scope='Even if statistical criteria pass, final goal completion needs source/wire/official outcomes and resource audit. Partial results cannot trigger early success.')
    write(REPORT, result)
    return result


def _successor_drained(endpoint,index,gate_name):
    tag=SCREENS[index][0]
    path=ART/('tb21_queue_'+tag+'.json')
    if not path.exists():
        return True
    queue=json.loads(path.read_text())
    finished=(queue.get('phase')=='terminal' and not process_live(queue.get('pid')))
    gate_path=ART/gate_name
    gate=json.loads(gate_path.read_text()) if gate_path.exists() else {}
    if not finished and not (gate.get('previous_confirmation_priority') is True
            and queue.get('previous_confirmation_pause_acknowledged') is True):
        return False
    started=[r for r in queue['rows'] if r['endpoint']==endpoint and r['phase']!='registered']
    if not started:
        return True
    analysis=json.loads((ART/('tb21_analysis_'+tag+'.json')).read_text())
    audit=json.loads((ART/('sampling_mechanism_audit_'+tag+'.json')).read_text())
    outcomes={(r['task'],r['arm']):r for r in analysis['records']}
    checked={(r['task'],r['arm']):r['all_checked_consistent'] is True for r in audit['static_records']}
    return all(not process_live(r.get('pid')) and outcomes[r['task'],r['arm']]['phase']=='terminal'
        and outcomes[r['task'],r['arm']]['resources'] and outcomes[r['task'],r['arm']]['cleanup']
        and checked.get((r['task'],r['arm'])) for r in started)


def successor_drained(endpoint):
    return (_successor_drained(endpoint,3,'length_thought_start_gate_round255_20261017.json')
        and _successor_drained(endpoint,4,'singleton_length_start_gate_round269_20261017.json'))


def endpoint_admission(manifest, queue):
    tag = SCREENS[2][0]
    other = json.loads((ART/('tb21_queue_'+tag+'.json')).read_text())
    other_analysis = json.loads((ART/('tb21_analysis_'+tag+'.json')).read_text())
    other_audit = json.loads((ART/('sampling_mechanism_audit_'+tag+'.json')).read_text())
    if manifest['development_tag'] in [tag,SCREENS[3][0],SCREENS[4][0]]:
        paused = other_analysis['attempts_complete']
    else:
        paused = json.loads((ART/'native_public_progress_start_gate_round226_20261017.json').read_text()).get('previous_confirmation_priority') is True
    if manifest['development_tag']==SCREENS[4][0]:
        previous=json.loads((ART/('tb21_analysis_'+SCREENS[3][0]+'.json')).read_text())
        paused=paused and previous['attempts_complete']
    checked = {(r['task'],r['arm']):r['all_checked_consistent'] is True
               for r in other_audit['static_records']}
    outcomes = {(r['task'],r['arm']):r for r in other_analysis['records']}
    eligible = {}
    for endpoint in {r['endpoint'] for r in manifest['rows']}:
        started = [r for r in other['rows'] if r['endpoint']==endpoint and r['phase']!='registered']
        eligible[endpoint] = paused and successor_drained(endpoint) and all(not process_live(r.get('pid'))
            and outcomes[(r['task'],r['arm'])]['phase']=='terminal'
            and outcomes[(r['task'],r['arm'])]['resources'] and outcomes[(r['task'],r['arm'])]['cleanup']
            and checked.get((r['task'],r['arm'])) for r in started)
    readiness = endpoints_ready(dict(rows=[r for r in manifest['rows'] if eligible[r['endpoint']]]))
    own = {r['pid'] for r in queue['rows'] if r.get('pid')}
    registry = snapshot()
    available = {}
    for endpoint in eligible:
        other_slots = sum(r['slots'] for r in registry['reservations']
            if r['endpoint']==canonical_endpoint(endpoint) and r['owner_pid'] not in own)
        available[endpoint] = max(0,4-other_slots) if eligible[endpoint] and readiness.get(endpoint) else 0
    current = json.loads(AUDIT.read_text()) if AUDIT.exists() else {}
    if current.get('all_checked_consistent') is False:
        available = {e:0 for e in available}
    return available


def schedule(resume=False):
    assert MANIFEST.exists(), 'Prepare a fully eligible frozen candidate explicitly before scheduling.'
    manifest = json.loads(MANIFEST.read_text())
    if QUEUE.exists():
        queue = json.loads(QUEUE.read_text())
        assert resume and not process_live(queue['pid'])
    else:
        queue = dict(rows=manifest['rows'])
    import os
    queue.update(pid=os.getpid(),phase='confirmation_waiting_released_endpoint')
    while True:
        for row in queue['rows']:
            if row['phase']=='driver_started' and not process_live(row['pid']):
                row['phase']='driver_terminal'
        capacity = endpoint_admission(manifest,queue)
        for endpoint in sorted(capacity):
            active = sum(r['phase']=='driver_started' and r['endpoint']==endpoint for r in queue['rows'])
            for row in queue['rows']:
                if active>=capacity[endpoint]:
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
        queue.update(at=datetime.now(timezone.utc).isoformat(),capacity=capacity)
        write(QUEUE,queue)
        analysis = analyze()
        write(STATE,dict(at=queue['at'],pid=os.getpid(),phase='confirming',valid=analysis['valid'],planned=201))
        if all(r['phase']=='driver_terminal' for r in queue['rows']):
            queue['phase']='terminal'
            write(QUEUE,queue)
            return
        time.sleep(30)


def watch():
    import os
    sys.path[:0]=[str(SOURCE),str(ROOT),'/cpfs01/pnx/terminal-bench-2-1']
    manifest=json.loads(MANIFEST.read_text())
    if manifest['candidate']=='singleton_length_thought_native':
        from scripts.audit_singleton_length_round267 import audit_trial
    elif manifest['candidate']=='length_thought_native':
        from scripts.audit_length_thought_round256 import audit_trial
    else:
        from scripts.audit_native_public_progress_round225 import audit_trial
    cached={}
    while True:
        for row in manifest['rows']:
            path=Path(row['outcome'])
            if row['name'] not in cached and path.exists() and json.loads(path.read_text()).get('phase')=='terminal':
                cached[row['name']]=dict(task=row['task'],**audit_trial(path.parent,row['arm']))
        write(AUDIT,dict(at=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),terminal_checked=len(cached),
            all_checked_consistent=all(r['all_checked_consistent'] is True for r in cached.values()) if cached else None,
            static_records=list(cached.values()),task_gain_proven=False))
        if QUEUE.exists():
            queue=json.loads(QUEUE.read_text())
            if queue['phase']=='terminal' and not process_live(queue['pid']):
                return
        time.sleep(45)


async def trial(name):
    sys.path[:0] = [str(SOURCE), str(ROOT), '/cpfs01/pnx/terminal-bench-2-1']
    from power_agent.publication_trace_round186 import install_final_only_publication_dump
    install_final_only_publication_dump()
    from scripts import tb21_two_machine_round68 as driver
    driver.SOURCE, driver.MANIFEST = SOURCE, MANIFEST
    await driver.trial(name)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--eligibility',action='store_true')
    parser.add_argument('--prepare-selected',action='store_true')
    parser.add_argument('--schedule',action='store_true')
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--watch',action='store_true')
    parser.add_argument('--analyze',action='store_true')
    parser.add_argument('--trial')
    args=parser.parse_args()
    if args.eligibility:
        print(json.dumps(select_development_candidate()))
    elif args.prepare_selected:
        print(json.dumps(prepare_selected()))
    elif args.schedule or args.resume:
        schedule(args.resume)
    elif args.watch:
        watch()
    elif args.analyze:
        print(json.dumps(analyze()))
    elif args.trial:
        asyncio.run(trial(args.trial))
