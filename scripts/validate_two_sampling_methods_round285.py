"""Complete both frozen single-path policies on seven user-authorized endpoints.

Completed development attempts and controls are references, never rerun. New
method results are separated from development and from reused historical controls.
"""
import argparse
import asyncio
from collections import Counter
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import urllib.request

ROOT = Path('/cpfs01/pnx/power_agent')
ART = ROOT/'artifacts'
TAG = 'qwen35_two_methods_seven_hosts_round285_20261018'
SOURCE = ART/('tb21_source_'+TAG)
MANIFEST = ART/('tb21_manifest_'+TAG+'.json')
QUEUE = ART/('tb21_queue_'+TAG+'.json')
REPORT = ART/('tb21_analysis_'+TAG+'.json')
DEST = ART/TAG
ROUND90_MANIFEST = ART/'tb21_full80k_manifest_qwen35_round90_20261014.json'
ROUND90_REFERENCE = DEST/'round90_native_reference.json'
PYTHON = '/cpfs01/pnx/miniconda3/envs/tb2.1/bin/python'
ENDPOINTS = [f'http://109.22.128.{n}:18600/v1' for n in [162,148,147,157,161,144,150]]
ARMS = ['length_thought_native', 'native_screen_feedback_recipe']
DEVELOPMENT = dict(length_thought_native='qwen35_length_thought_screen_round255_20261017',
                   native_screen_feedback_recipe='qwen35_native_feedback_screen_round215_20261017')
sys.path[:0] = [str(SOURCE), str(ROOT), '/cpfs01/pnx/terminal-bench-2-1']


def stamp():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')
    temp.replace(path)


def manifest(tag):
    return read(ART/('tb21_manifest_'+tag+'.json'))


def endpoint_key(endpoint):
    return endpoint.split('//')[1].split(':')[0].split('.')[-1]


def server_info(endpoint):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    root = endpoint.removesuffix('/v1')
    with opener.open(root+'/get_server_info', timeout=12) as response:
        info = json.load(response)
    args = info.get('internal_states', [info])[0]
    fields = ['model_path','tp_size','dp_size','dtype','context_length','max_running_requests',
              'sampling_backend','attention_backend','enable_deterministic_inference',
              'random_seed','disable_overlap_schedule']
    result = dict(endpoint=endpoint, at=stamp(), **{k:args.get(k) for k in fields},
                  version=info.get('version'), max_total_num_tokens=info.get('max_total_num_tokens'))
    result['compatible'] = (args.get('model_path')=='/cpfs01/models/Qwen/Qwen3.5-35B-A3B'
        and args.get('tp_size')==8 and args.get('context_length')==262144
        and args.get('sampling_backend')=='flashinfer' and args.get('max_running_requests',0)>=8)
    return result


def prepare():
    if MANIFEST.exists():
        return read(MANIFEST)
    from harbor.models.trial.config import TrialConfig
    old = manifest(DEVELOPMENT[ARMS[0]])
    pilot = manifest('qwen35_code_recipe_pilot_round158_20261016')
    confirm = manifest('qwen35_sampling_confirmation_round171_20261016')
    original = manifest('qwen35_prefix_native_baseline_round129_20261016')
    tasks = sorted(original['tasks'])
    dev_tasks = set(old['tasks'])
    assert len(tasks)==89 and len(dev_tasks)==16
    assert not dev_tasks & set(confirm['tasks'])
    assert set(tasks)==dev_tasks | set(confirm['tasks']) | set(pilot['tasks'])
    SOURCE.mkdir(parents=True)
    shutil.copytree(old['source_snapshot'], SOURCE, dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copyfile(__file__, SOURCE/'scripts'/Path(__file__).name)
    # Both old independent audits receive the same actual request body. The
    # policies themselves are copied byte-for-byte from their original snapshots.
    driver = SOURCE/'scripts/tb21_two_machine_round68.py'
    text = driver.read_text()
    marker = "                if hasattr(self, 'phase_reply_serial'):"
    assert text.count(marker)==1
    text = text.replace(marker, "                with (directory / 'native_screen_recipe_requests_round215.jsonl').open('a') as stream:\n                    stream.write(json.dumps(dict(serial=stats['requests'],at=stamp(),payload=body))+'\\n')\n"+marker)
    compile(text, str(driver), 'exec')
    driver.write_text(text)
    for name in ['audit_length_thought_round256.py','audit_native_feedback_screen_round215.py',
                 'probe_native_screen_feedback_transport_round214.py']:
        shutil.copyfile(ROOT/'scripts'/name, SOURCE/'scripts'/name)
    config_dir = ART/('tb21_configs_'+TAG)
    config_dir.mkdir()
    rows, references = [], {arm:{} for arm in ARMS}
    originals = {r['task']:r for r in original['rows']}
    continuation = sorted(set(tasks)-dev_tasks)
    for arm in ARMS:
        development = manifest(DEVELOPMENT[arm])
        selected = [r for r in development['rows'] if r['arm']==arm]
        implementation = read(selected[0]['configuration'])
        policy_file = ('prefix_length_thought_recipe_round252.py' if arm==ARMS[0]
                       else 'native_screen_feedback_recipe_round210.py')
        assert (SOURCE/'power_agent'/policy_file).read_bytes()==(
            Path(development['source_snapshot'])/'power_agent'/policy_file).read_bytes()
        for task in tasks:
            prior = development if task in dev_tasks else confirm if task in confirm['tasks'] else pilot
            refs = {ref:next(r for r in prior['rows'] if r['task']==task and r['arm']==ref)
                    for ref in ['native_stats','code_recipe']}
            references[arm][task] = refs
            if task in dev_tasks:
                reused = next(r for r in selected if r['task']==task)
                outcome = read(reused['outcome'])
                assert outcome['phase']=='terminal' and outcome['cleanup_complete']
                rows.append(dict(reused, reused=True, source_snapshot=development['source_snapshot'],
                                 phase='reused_terminal', scope='development16'))
                continue
            index = continuation.index(task)
            endpoint = ENDPOINTS[index % len(ENDPOINTS)]
            base = refs['code_recipe']
            config = read(base['configuration'])
            name = f'tb21-{arm}-{task}-{TAG}'
            config.update(trial_name=name, trials_dir=str(ART/('tb21_trials_'+TAG)))
            config['agent'].update(name='seven-host-'+arm, concurrency_group=name,
                                  import_path=implementation['agent']['import_path'])
            kwargs = config['agent']['kwargs']
            kwargs.update(experiment_arm=arm, api_base=endpoint,
                          repair_index_path=str(SOURCE/'repair_memory.json'),
                          experience_index_path=str(SOURCE/'compiled_training_experience.json'))
            assert kwargs['llm_kwargs']['max_tokens']==80000
            # These inherited kwargs agree across methods; do not import a
            # development task's time budget into a different benchmark task.
            ignored = {'experiment_arm','api_base','sampling_budget_sec','sampling_boundary_reserve_sec',
                       'llm_kwargs','repair_index_path','experience_index_path'}
            original_kwargs = implementation['agent']['kwargs']
            assert all(kwargs.get(k)==original_kwargs.get(k)
                       for k in set(kwargs)|set(original_kwargs) if k not in ignored)
            TrialConfig.model_validate(config)
            path = config_dir/(name+'.json')
            write(path,config)
            public = SOURCE/'task_public_inputs'/task
            public.mkdir(exist_ok=True, parents=True)
            for filename in ['instruction.md','task.toml']:
                shutil.copyfile(Path(config['task']['path'])/filename, public/filename)
            archive = Path(config['environment']['kwargs']['original_archive'])
            assert archive.exists() and archive.stat().st_size>0, str(archive)
            rows.append(dict(name=name,task=task,arm=arm,endpoint=endpoint,seed=base['seed'],
                pool='seven-host-methods',configuration=str(path),reused=False,
                scope='confirmation67' if task in confirm['tasks'] else 'extension6',
                outcome=str(Path(config['trials_dir'])/name/'outcome.json'),phase='registered'))
    new = [r for r in rows if not r['reused']]
    # Interleave policies and tasks; assignments are fixed without reading scores.
    order = {(task,arm):i*2+j for i,task in enumerate(continuation) for j,arm in enumerate(ARMS)}
    new.sort(key=lambda r:order[r['task'],r['arm']])
    result = dict(registered_at=stamp(),tasks=tasks,arms=ARMS,rows=[r for r in rows if r['reused']]+new,
        references=references,source_snapshot=str(SOURCE),endpoints=ENDPOINTS,
        cap_per_endpoint=8,reply_cap=80000,reused_method_attempts=32,new_method_attempts=len(new),
        new_baseline_attempts=0,original_resources_and_agent_verifier_timeouts=True,
        inherited_environment_build_timeout_multiplier=10,
        request_sampling_seed=None,
        reuse_policy='Keep original outcomes, including unknown grades; no score-based reruns. Controls fixed from matching development, confirmation171, pilot158 cohorts.',
        scope='89-task completion; confirmation67 and extension6 separately reported. Historical controls run on other endpoints/times; no simultaneous same-host causal claim. Both methods user-authorized regardless of old development promotion gate.')
    assert len(new)==146 and len(rows)==178
    write(MANIFEST,result)
    return result


async def qualify(endpoint):
    import httpx
    from dotenv import load_dotenv
    from scripts.shared_endpoint_actor_reservations import acquire, release
    from scripts import probe_native_screen_feedback_transport_round214 as feedback
    from power_agent.prefix_length_thought_recipe_round252 import PrefixLengthThoughtAgent
    from power_agent.length_thought_audit_round252 import audit_length_thought_reply
    from research.sampling.power_sampling import _Usage
    load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env')
    dest = DEST/('qualification_'+endpoint_key(endpoint))
    dest.mkdir(parents=True, exist_ok=True)
    result_path = dest/'result.json'
    if result_path.exists():
        return read(result_path)
    assert not (dest/'registration.json').exists(), 'Preserve existing qualification attempt'
    info = server_info(endpoint)
    write(dest/'registration.json',dict(at=stamp(),server=info,formal_reply_cap=80000,
        diagnostic_caps=[4096,2050],controlled_fixtures=True,environment_calls=0))
    assert info['compatible'], info
    claim = acquire(endpoint,1,TAG+'-qualification','seven-host-qualification')
    assert claim is not None
    costs = dict(requests=0,responses=0,known_input_tokens=0,known_output_tokens=0)
    try:
        m=read(MANIFEST)
        config=read(next(r['configuration'] for r in m['rows'] if not r['reused'] and r['endpoint']==endpoint))
        feedback.DEST=dest
        cases=await feedback.qualify(endpoint,config,costs)
        fixtures=read(ART/'length_thought_transport_round253_20261017/fixtures.json')
        kwargs=dict(config['agent']['kwargs'],experiment_arm='length_thought_native',api_base=endpoint)
        model=PrefixLengthThoughtAgent(model_name=config['agent']['model_name'],logs_dir=dest,**kwargs)._llm
        await model._client.aclose()
        wire=[]
        async def before(request):
            costs['requests']+=1
            request.extensions['qualification_serial']=costs['requests']
            request.extensions['qualification_payload']=json.loads(request.content)
            with (dest/'length_wire.jsonl').open('a') as f:
                f.write(json.dumps(dict(event='request',serial=costs['requests'],payload=json.loads(request.content)))+'\n')
        async def after(response):
            await response.aread()
            data=response.json();costs['responses']+=1
            meta=data['meta_info']
            costs['known_input_tokens']+=meta['prompt_tokens']
            costs['known_output_tokens']+=meta['completion_tokens']
            wire.append(dict(payload=response.request.extensions['qualification_payload'],response=data))
            with (dest/'length_wire.jsonl').open('a') as f:
                f.write(json.dumps(dict(event='response',serial=response.request.extensions['qualification_serial'],response=data))+'\n')
        prior=fixtures['prior_reply_ids']
        model.phase_existing_reply_ids=list(prior)
        async with httpx.AsyncClient(trust_env=False,timeout=300.,event_hooks=dict(request=[before],response=[after])) as client:
            model._client=client
            ids,base,q,stopped=await model._generate_suffix_at_temperature(
                fixtures['input_prompt_ids']+list(prior),2050,_Usage(),.6)
        audit=audit_length_thought_reply(wire,dict(completion_token_ids=ids,base_logprobs=base,
            proposal_logprobs=q),reply_cap=len(prior)+2050,prior=prior,enabled=True)
        assert audit['consistent'] and model.returned_budget.used==len(ids)
        assert any(s['phase']=='long_thought' and s['prefix_reply_tokens']==8192 for s in model.phase_records)
        result=dict(at=stamp(),endpoint=endpoint,qualified=True,server=info,
            feedback_cases=cases,length_boundary_audit=audit,length_stages=model.phase_records,
            costs=costs,task_gain_proven=False)
        write(result_path,result)
        return result
    except BaseException as error:
        write(dest/'failure.json',dict(at=stamp(),error=type(error).__name__+': '+str(error),costs=costs))
        raise
    finally:
        release(claim['token'])


async def trial(name):
    sys.path[:0]=[str(SOURCE),str(ROOT),'/cpfs01/pnx/terminal-bench-2-1']
    from power_agent.publication_trace_round186 import install_final_only_publication_dump
    install_final_only_publication_dump()
    from scripts import tb21_two_machine_round68 as driver
    driver.SOURCE,driver.MANIFEST=SOURCE,MANIFEST
    await driver.trial(name)


_OUTCOME_CACHE = {}
_HISTORICAL_SUMMARIES = None
_DURATION_CACHE = {}


def elapsed_seconds(path):
    """Read the driver's final duration without loading its large trajectory."""
    path=Path(path)
    if not path.exists():
        return None
    version=path.stat().st_mtime_ns
    cached=_DURATION_CACHE.get(str(path))
    if cached and cached[0]==version:
        return cached[1]
    with path.open('rb') as stream:
        stream.seek(max(0,path.stat().st_size-4096))
        tail=stream.read().decode('utf-8',errors='replace')
    match=re.search(r'"seconds"\s*:\s*([0-9.eE+\-]+)\s*\}\s*$',tail)
    value=float(match.group(1)) if match else None
    _DURATION_CACHE[str(path)]=(version,value)
    return value


def complete_usage(row):
    rpc=row.get('physical_RPC')
    return bool(rpc is not None and row.get('billing') is True
                and rpc.get('requests')==rpc.get('responses')==rpc.get('valid_output_responses'))


def cost_comparison(records,candidate,reference):
    """Use identical scored tasks; separately give exact-accounting subset ratios."""
    left={r['task']:r for r in records if r['arm']==candidate and r['valid']}
    right={r['task']:r for r in records if r['arm']==reference and r['valid']}
    pairs=[(left[t],right[t]) for t in sorted(left.keys() & right.keys())]
    complete=[(a,b) for a,b in pairs if complete_usage(a) and complete_usage(b)]

    def summarize(items):
        result=dict(pairs=len(items),tasks=[a['task'] for a,b in items])
        for key,index in [('candidate',0),('native',1)]:
            rows=[pair[index] for pair in items]
            totals={k:sum((r.get('physical_RPC') or {}).get(k,0) for r in rows)
                    for k in ['requests','responses','known_input_tokens','known_output_tokens']}
            totals['records_without_rpc']=sum(r.get('physical_RPC') is None for r in rows)
            totals['unknown_final_usage_requests']=totals['requests']-totals['responses']
            totals['complete_accounting']=all(complete_usage(r) for r in rows)
            result[key]=totals
        timed=[(a,b) for a,b in items if a.get('seconds') is not None and b.get('seconds') is not None]
        result['timing']=dict(pairs=len(timed),candidate_trial_seconds=sum(a['seconds'] for a,b in timed),
                             native_trial_seconds=sum(b['seconds'] for a,b in timed))
        ratios={}
        for field,label in [('known_input_tokens','input_tokens'),('known_output_tokens','output_tokens'),
                            ('requests','requests')]:
            denominator=result['native'][field]
            ratios[label]=result['candidate'][field]/denominator if denominator else None
        denominator=result['timing']['native_trial_seconds']
        ratios['trial_elapsed_seconds']=result['timing']['candidate_trial_seconds']/denominator if denominator else None
        result['candidate_over_native_ratios']=ratios
        return result

    return dict(same_scored_task_pairs=summarize(pairs),fully_accounted_same_task_pairs=summarize(complete),
        ratios_on_incomplete_accounting_are_known_usage_only=True,
        input_tokens_include_cache=True,usd_and_gpu_seconds_unavailable=True,
        elapsed_scope='Sum of whole trial durations including environment preparation and verification; historical machines/concurrency/time periods differ, not an inference-speed causal estimate.',
        excluded_unscored_tasks=sorted((set(r['task'] for r in records if r['arm']==candidate))-(left.keys() & right.keys())))


def outcome_summary(path, historical=False):
    global _HISTORICAL_SUMMARIES
    if historical:
        if _HISTORICAL_SUMMARIES is None:
            _HISTORICAL_SUMMARIES = {}
            for tag in list(DEVELOPMENT.values())+['qwen35_sampling_confirmation_round171_20261016',
                                                  'qwen35_code_recipe_pilot_round158_20261016']:
                summary=read(ART/('tb21_analysis_'+tag+'.json'))
                _HISTORICAL_SUMMARIES.update({r['outcome']:r for r in summary['records']})
        return _HISTORICAL_SUMMARIES[str(path)]
    from scripts.tb21_full80k_round84 import official_score_valid
    path=Path(path)
    if not path.exists():
        return dict(phase='pending',reward=None,valid=False)
    version=path.stat().st_mtime_ns
    cached=_OUTCOME_CACHE.get(str(path))
    if cached and cached[0]==version:
        return cached[1]
    o=read(path)
    result=dict(phase=o.get('phase','pending'),reward=o.get('raw_reward'),valid=official_score_valid(o),
        resources=o.get('actual_resources_verified',False),cleanup=o.get('cleanup_complete',False),
        physical_RPC=o.get('physical_RPC'),exception=o.get('original_exception'),
        billing=o.get('output_charge_verified',False))
    _OUTCOME_CACHE[str(path)]=(version,result)
    return result


def prepare_round90_reference():
    """Freeze the one requested baseline run; never select between its seeds."""
    from scripts.tb21_full80k_round84 import official_score_valid
    original=read(ROUND90_MANIFEST)
    rows=[r for r in original['rows'] if r['arm']=='base80k' and r['stage']!='qualification']
    assert len(rows)==89 and len({r['task'] for r in rows})==89
    records=[]
    for row in rows:
        config=read(row['configuration'])
        assert config['agent']['model_name']=='openai/Qwen/Qwen3.5-35B-A3B'
        o=read(row['outcome'])
        records.append(dict(task=row['task'],arm='native_stats',endpoint=row['endpoint'],
            outcome=row['outcome'],configuration=row['configuration'],phase=o.get('phase'),
            reward=o.get('raw_reward'),valid=official_score_valid(o),
            physical_RPC=o.get('physical_RPC'),billing=o.get('output_charge_verified',False),
            resources=o.get('actual_resources_verified',False),cleanup=o.get('cleanup_complete',False),
            exception=o.get('original_exception'),seconds=elapsed_seconds(row['outcome'])))
    result=dict(at=stamp(),source_manifest=str(ROUND90_MANIFEST),model='Qwen3.5-35B-A3B',
        source_arm='base80k',task_count=89,valid=sum(r['valid'] for r in records),
        successes=sum(r['valid'] and r['reward']==1 for r in records),records=records,
        scope='Only original round90 final task outcomes, including original registered infrastructure refills. No later baseline batches, seed selection, new generation or grading. Paired task intersections with each current method determine report denominators.')
    write(ROUND90_REFERENCE,result)
    return result


def analyze():
    from scripts.tb21_full80k_round84 import official_score_valid
    from scripts.sampling_confirmation_round171 import paired_summary
    m=read(MANIFEST)
    round90=read(ROUND90_REFERENCE)
    native_reference={r['task']:r for r in round90['records']}
    records=[]
    for row in m['rows']:
        path=Path(row['outcome']);o=outcome_summary(path,historical=row['reused'])
        records.append(dict(task=row['task'],arm=row['arm'],endpoint=row['endpoint'],
            scope=row['scope'],reused=row['reused'],phase=o.get('phase','pending'),
            reward=o.get('reward'),valid=o['valid'],outcome=str(path),
            resources=o.get('resources',False),cleanup=o.get('cleanup',False),
            physical_RPC=o.get('physical_RPC'),exception=o.get('exception'),
            billing=o.get('billing',False),seconds=elapsed_seconds(path) if o.get('phase')=='terminal' else None))
    comparisons={}
    native_costs={}
    for arm in ARMS:
        comparisons[arm]={}
        native_costs[arm]={}
        for scope in ['all89','development16','confirmation67','extension6']:
            selected=[r for r in records if r['arm']==arm and (scope=='all89' or r['scope']==scope)]
            controls=[]
            for row in selected:
                for ref,spec in m['references'][arm][row['task']].items():
                    if ref=='native_stats':
                        controls.append(dict(native_reference[row['task']]))
                        continue
                    o=outcome_summary(spec['outcome'],historical=True)
                    controls.append(dict(task=row['task'],arm=ref,endpoint=spec['endpoint'],
                        reward=o.get('reward'),valid=o['valid'],outcome=spec['outcome'],
                        physical_RPC=o.get('physical_RPC'),billing=o.get('billing',False),
                        seconds=elapsed_seconds(spec['outcome'])))
            comparisons[arm][scope]={ref:paired_summary(selected+controls,arm,ref,
                final=all(r['phase']=='terminal' for r in selected)) for ref in ['native_stats','code_recipe']}
            native_costs[arm][scope]=cost_comparison(selected+controls,arm,'native_stats')
    fresh=[r for r in records if not r['reused']]
    costs={k:sum((r['physical_RPC'] or {}).get(k,0) for r in fresh)
           for k in ['requests','responses','known_input_tokens','known_output_tokens']}
    result=dict(at=stamp(),new_planned=146,new_terminal=sum(r['phase']=='terminal' for r in fresh),
        new_valid=sum(r['valid'] for r in fresh),reused_method_attempts=32,new_baseline_attempts=0,
        arms={a:dict(attempted=sum(r['phase']=='terminal' for r in records if r['arm']==a),
            valid=sum(r['valid'] for r in records if r['arm']==a),
            successes=sum(r['valid'] and r['reward']==1 for r in records if r['arm']==a)) for a in ARMS},
        comparisons=comparisons,records=records,new_formal_costs=costs,
        native_cost_comparisons=native_costs,
        default_reporting_scope='all89 including original16 method attempts; primary native baseline fixed to original Qwen3.5 round90 base80k only. Unknown grades remain unknown.',
        native_baseline=dict(name='round90 base80k',source_manifest=str(ROUND90_MANIFEST),
            reference_snapshot=str(ROUND90_REFERENCE),tasks=89,valid=round90['valid'],
            successes=round90['successes'],model=round90['model']),
        primary_summary={arm:dict(overall=dict(
            attempted=sum(r['phase']=='terminal' for r in records if r['arm']==arm),
            valid=sum(r['valid'] for r in records if r['arm']==arm),
            successes=sum(r['valid'] and r['reward']==1 for r in records if r['arm']==arm)),
            versus_native=comparisons[arm]['all89']['native_stats'],
            native_cost=native_costs[arm]['all89']) for arm in ARMS},
        unknown_final_usage_requests=costs['requests']-costs['responses'],
        scope=m['scope'],task_gain_proven=False)
    write(REPORT,result)
    return result


def audit_one(row):
    if row['arm']=='length_thought_native':
        from scripts.audit_length_thought_round256 import audit_trial
    else:
        from scripts.audit_native_feedback_screen_round215 import audit_trial
    return audit_trial(Path(row['outcome']).parent,row['arm'])


def run_audit(name):
    row=next(r for r in read(MANIFEST)['rows'] if r['name']==name)
    try:
        result=audit_one(row)
    except Exception as error:
        result=dict(all_checked_consistent=False,error=type(error).__name__+': '+str(error))
    write(DEST/'audits'/(name+'.json'),result)


def schedule():
    from scripts.shared_endpoint_actor_reservations import process_live, snapshot, canonical_endpoint
    lock=DEST/'coordinator.lock'
    DEST.mkdir(exist_ok=True)
    with lock.open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        m=read(MANIFEST)
        if QUEUE.exists():
            q=read(QUEUE)
            assert not process_live(q.get('pid')), 'Coordinator already live'
        else:
            q=dict(rows=[dict(r) for r in m['rows']],qualifications={},audits={})
        q.update(pid=os.getpid(),at=stamp(),cap_per_endpoint=8)
        children={}
        while True:
            for pid,p in list(children.items()):
                if p.poll() is not None:
                    del children[pid]
            for row in q['rows']:
                if row['phase']=='driver_started' and not process_live(row['pid']):
                    row['phase']='driver_terminal'
            for endpoint in ENDPOINTS:
                key=endpoint_key(endpoint)
                item=q['qualifications'].get(endpoint)
                proof=DEST/('qualification_'+key)/'result.json'
                if proof.exists() and not (item and item['phase']=='audit_review'):
                    q['qualifications'][endpoint]=dict(phase='qualified',proof=str(proof))
                elif item is None:
                    with (ROOT/'logs'/f'{TAG}-qualification-{key}.log').open('x') as stream:
                        p=subprocess.Popen([PYTHON,str(SOURCE/'scripts'/Path(__file__).name),'--qualify',endpoint],
                            cwd=SOURCE,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
                    children[p.pid]=p
                    q['qualifications'][endpoint]=dict(phase='started',pid=p.pid)
                elif item['phase']=='started' and not process_live(item['pid']):
                    item['phase']='failed_needs_review'
            reservations=snapshot()['reservations']
            own={r.get('pid') for r in q['rows'] if r['phase']=='driver_started'}
            for endpoint in ENDPOINTS:
                if q['qualifications'][endpoint]['phase']!='qualified':
                    continue
                active=sum(r['phase']=='driver_started' and r['endpoint']==endpoint for r in q['rows'])
                foreign=sum(r['slots'] for r in reservations if r['endpoint']==canonical_endpoint(endpoint) and r['owner_pid'] not in own)
                for row in q['rows']:
                    if active>=max(0,8-foreign):
                        break
                    if row['endpoint']!=endpoint or row['phase']!='registered':
                        continue
                    if Path(row['outcome']).exists():
                        raise RuntimeError('Inspect existing attempt before changing queue state: '+row['name'])
                    with (ROOT/'logs'/(row['name']+'.log')).open('x') as stream:
                        p=subprocess.Popen([PYTHON,str(SOURCE/'scripts'/Path(__file__).name),'--trial',row['name']],
                            cwd=SOURCE,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
                    children[p.pid]=p
                    row.update(phase='driver_started',pid=p.pid,started_at=stamp())
                    active+=1
            q.update(at=stamp(),phase='running',active_by_endpoint={e:sum(r['phase']=='driver_started' and r['endpoint']==e for r in q['rows']) for e in ENDPOINTS})
            write(QUEUE,q)
            result=analyze()
            # Large trace replays run separately so they do not stop dispatch or
            # liveness checks. At most two audit processes read full traces.
            auditing=sum(a.get('phase')=='started' and process_live(a.get('pid'))
                         for a in q['audits'].values())
            for row in q['rows']:
                if row['phase']!='driver_terminal':
                    continue
                path=DEST/'audits'/(row['name']+'.json')
                item=q['audits'].get(row['name'])
                if path.exists() and not (item and item.get('phase')=='complete'):
                    check=read(path)
                    q['audits'][row['name']]=dict(phase='complete',proof=str(path),
                        all_checked_consistent=check.get('all_checked_consistent'))
                    if check.get('all_checked_consistent') is not True:
                        q['qualifications'][row['endpoint']]['phase']='audit_review'
                elif item is None and auditing<2:
                    with (ROOT/'logs'/(row['name']+'-audit.log')).open('x') as stream:
                        p=subprocess.Popen([PYTHON,str(SOURCE/'scripts'/Path(__file__).name),'--audit',row['name']],
                            cwd=SOURCE,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
                    children[p.pid]=p
                    q['audits'][row['name']]=dict(phase='started',pid=p.pid)
                    auditing+=1
                elif item and item.get('phase')=='started' and not process_live(item['pid']) and not path.exists():
                    item['phase']='failed_needs_review'
                    q['qualifications'][row['endpoint']]['phase']='audit_review'
            audits_complete=sum(a.get('phase')=='complete' for a in q['audits'].values())==146
            if all(r['phase'] in ['driver_terminal','reused_terminal'] for r in q['rows']) and audits_complete:
                q.update(phase='all_attempts_terminal_pending_review',at=stamp())
                write(QUEUE,q)
                return
            write(QUEUE,q)
            time.sleep(20)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--prepare',action='store_true')
    parser.add_argument('--schedule',action='store_true')
    parser.add_argument('--analyze',action='store_true')
    parser.add_argument('--trial')
    parser.add_argument('--qualify')
    parser.add_argument('--audit')
    parser.add_argument('--prepare-round90-reference',action='store_true')
    args=parser.parse_args()
    if args.prepare:
        m=prepare();print(json.dumps(dict(new=m['new_method_attempts'],reused=32,new_baseline=0)))
    elif args.schedule:
        schedule()
    elif args.analyze:
        r=analyze();print(json.dumps({k:r[k] for k in ['new_terminal','new_valid','arms']}))
    elif args.trial:
        asyncio.run(trial(args.trial))
    elif args.qualify:
        asyncio.run(qualify(args.qualify))
    elif args.audit:
        run_audit(args.audit)
    elif args.prepare_round90_reference:
        r=prepare_round90_reference()
        print(json.dumps({k:r[k] for k in ['task_count','valid','successes','model']}))
