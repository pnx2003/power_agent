"""Qwen3.5 single-path next-token value guidance and matched zero-strength control."""
import argparse
import asyncio
from collections import Counter
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import urllib.request

ROOT=Path('/cpfs01/pnx/power_agent')
sys.path[:0]=[str(ROOT),'/cpfs01/pnx/terminal-bench-2-1']
from scripts.shared_endpoint_actor_reservations import process_live
from scripts.tb21_full80k_round84 import official_score_valid
from scripts.tb21_grounded_repair_round73 import write
TAG='qwen35_prefix_value_full_round128_20261016'
ART=ROOT/'artifacts'
SOURCE=ART/('tb21_source_'+TAG)
MANIFEST=ART/('tb21_manifest_'+TAG+'.json')
QUEUE=ART/('tb21_queue_'+TAG+'.json')
REPORT=ART/('tb21_analysis_'+TAG+'.json')
PYTHON='/cpfs01/pnx/miniconda3/envs/tb2.1/bin/python'
ARMS=['process_zero','process_value']
DEV_TASKS=['portfolio-optimization','multi-source-data-merger','pytorch-model-recovery']
TASKS=sorted(set(json.loads((ART/'tb21_full80k_manifest_qwen35_round90_20261014.json').read_text())['tasks'])-set(DEV_TASKS))
ENDPOINTS=['http://127.0.0.1:18610/v1','http://109.22.128.147:18600/v1']

def stamp():return datetime.now(timezone.utc).isoformat()


def endpoint_ready(endpoint):
    try:
        opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(endpoint.removesuffix('/v1')+'/health',timeout=2) as response:
            return response.status==200
    except OSError:
        return False


def prepare():
    if MANIFEST.exists():return json.loads(MANIFEST.read_text())
    original=json.loads((ART/'tb21_full80k_manifest_qwen35_round90_20261014.json').read_text())
    pilot=json.loads((ART/'tb21_manifest_qwen35_prefix_value_round127_20261016.json').read_text())
    shutil.copytree(pilot['source_snapshot'],SOURCE,ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copyfile(Path(__file__),SOURCE/'scripts'/Path(__file__).name)
    configs=ART/('tb21_configs_'+TAG);configs.mkdir()
    archives=ART/'terminal_bench_image_relay_round128_20261016';archives.mkdir(exist_ok=True)
    import tomllib
    from harbor.models.trial.config import TrialConfig
    rows=[];images=[]
    for index,task in enumerate(TASKS):
        old=next(r for r in original['rows'] if r['task']==task and r['arm']=='base80k' and r['stage']=='full89')
        image=tomllib.loads((Path('/cpfs01/pnx/terminal-bench-2-1/tasks')/task/'task.toml').read_text())['environment']['docker_image']
        published='registry-1.docker.io/'+image
        archive=archives/(task+'.tar');ready=archives/(task+'-ready.json')
        images.append(dict(task=task,published=published,archive=str(archive),ready=str(ready),phase='registered'))
        endpoint=ENDPOINTS[index%2]
        for arm in ARMS:
            cfg=json.loads(Path(old['configuration']).read_text())
            host='local' if index%2==0 else 'remote147'
            name=f'tb21-{arm}-{task}-{host}-{TAG}'
            cfg.update(trial_name=name,trials_dir=str(ART/('tb21_trials_'+TAG)))
            cfg['agent'].update(name='tb21-single-path-prefix-value-full-round128',import_path='power_agent.prefix_value_decoding_round127:PrefixValueAgent',concurrency_group=name)
            kw=cfg['agent']['kwargs']
            kw.update(experiment_arm=arm,api_base=endpoint,sampling_seed=2026106101,repair_index_path=str(SOURCE/'repair_memory.json'),experience_index_path=str(SOURCE/'compiled_training_experience.json'))
            assert kw['llm_kwargs']['max_tokens']==80000
            cfg['environment']['import_path']='power_agent.execution_archive_environment_round126:ExecutionArchiveEnvironment'
            cfg['environment']['kwargs'].update(original_archive=str(archive),original_published_image=published)
            TrialConfig.model_validate(cfg)
            config=configs/(name+'.json');write(config,cfg)
            rows.append(dict(name=name,task=task,arm=arm,seed=2026106101,endpoint=endpoint,pool='full' if arm=='process_zero' else 'validation',stage='full86',configuration=str(config),outcome=str(Path(cfg['trials_dir'])/name/'outcome.json'),archive_ready_file=str(ready),phase='registered'))
    record=dict(registered_at=stamp(),rows=rows,tasks=TASKS,arms=ARMS,images=images,source_snapshot=str(SOURCE),model='Qwen3.5-35B-A3B',TP_per_endpoint=8,endpoints=ENDPOINTS,reply_cap=80000,seed=2026106101,per_arm_per_endpoint_limit=4,per_endpoint_limit=8,total_actor_limit=16,method=pilot['method'],control=pilot['control'],value_scope=pilot['value_scope'],limitations=pilot['limitations']+["The86 extra tasks plus the separate3-task pilot give89 paired tasks /178 runs. Historical outcomes have been seen; not an untouched benchmark.","Endpoint assignment is by task index, identical for both arms; pooled results are additionally stratified by endpoint."],pilot_manifest=str(ART/'tb21_manifest_qwen35_prefix_value_round127_20261016.json'),all86_pairs_registered_before_new_round127_official_results=True,original_resources_and_timeouts=True,hidden_tests_used_online=False,new_seed_search=False,student_weights_frozen=True,method_source_same_as_pilot=True)
    write(MANIFEST,record);return record


def analyze():
    m=json.loads(MANIFEST.read_text());trials=[]
    for row in m['rows']:
        p=Path(row['outcome'])
        if not p.exists():continue
        outcome=json.loads(p.read_text())
        if outcome.get('phase')!='terminal':continue
        meta=(outcome.get('actor_metadata') or {}).get('metadata',{}).get('prefix_value_round127',{})
        step_path=p.parent/'agent/online_value_steps.jsonl'
        steps=[json.loads(l) for l in step_path.read_text().splitlines()] if step_path.exists() else []
        trials.append(dict(task=row['task'],arm=row['arm'],outcome=str(p),reward=outcome.get('raw_reward'),official_valid=official_score_valid(outcome),
            cleanup=outcome.get('cleanup_complete'),resources=outcome.get('actual_resources_verified'),billing_complete=outcome.get('output_charge_verified'),
            physical_RPC=outcome.get('physical_RPC'),seconds=outcome.get('seconds'),exception=outcome.get('original_exception'),driver_exception=outcome.get('driver_exception'),metadata=meta,
            observed_guidance_steps=len(steps),mean_TV=sum(s['distribution_TV'] for s in steps)/len(steps) if steps else 0.,
            discriminating_value_steps=sum(max(s['process_values'])-min(s['process_values'])>1e-6 for s in steps),
            mean_value_range=sum(max(s['process_values'])-min(s['process_values']) for s in steps)/len(steps) if steps else 0.,
            mean_top8_mass=sum(s['top_k_base_mass'] for s in steps)/len(steps) if steps else None))
    result=dict(at=stamp(),planned_trials=len(m['rows']),terminal_trials=len(trials),trials=trials,arms={},limitations=m['limitations'])
    for arm in ARMS:
        valid=[t for t in trials if t['arm']==arm and t['official_valid']]
        result['arms'][arm]=dict(scored=len(valid),successes=sum(t['reward']==1 for t in valid))
    ledger=[t['physical_RPC'] or {} for t in trials]
    result['costs']=dict(known_input_tokens=sum(x.get('known_input_tokens',0) for x in ledger),known_output_tokens=sum(x.get('known_output_tokens',0) for x in ledger),
        unknown_final_usage_requests=sum(x.get('requests',0)-x.get('valid_output_responses',0) for x in ledger),scope='Formal task runs only; native interface proof reported separately. Input includes cached tokens.')
    write(REPORT,result);return result


def schedule(resume=False):
    m=json.loads(MANIFEST.read_text())
    if QUEUE.exists():
        state=json.loads(QUEUE.read_text())
        if not resume or process_live(state['pid']):raise RuntimeError('Preserve live coordinator')
        state.update(pid=os.getpid(),resumed_at=stamp())
    else:state=dict(pid=os.getpid(),phase='waiting_pilot_mechanics',started_at=stamp(),rows=m['rows'])
    while True:
        for row in state['rows']:
            if row['phase']=='driver_started' and not process_live(row['pid']):row['phase']='driver_terminal'
        pilot=json.loads(Path(m['pilot_manifest']).read_text())
        first=[r for r in pilot['rows'] if r['task']=='portfolio-optimization']
        outcomes=[json.loads(Path(r['outcome']).read_text()) if Path(r['outcome']).exists() else {} for r in first]
        pilot_done=all(d.get('phase')=='terminal' for d in outcomes)
        proofs=[ART/'prefix_value_native_proof_round127_20261016.json',ART/'prefix_value_remote147_native_proof_round127_20261016.json']
        proof_ok=all(p.exists() and json.loads(p.read_text())['passed'] for p in proofs)
        mechanics=[]
        for row in first:
            directory=Path(row['outcome']).parent
            path=directory/'resource-readback.jsonl'
            resources=[json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
            steps=directory/'agent/online_value_steps.jsonl'
            mechanics.append(len({v['container'] for v in resources})>=3 and all(v['passed'] for v in resources) and steps.exists())
        # One complete valid grade (including zero) proves the end-to-end path.
        # Both arms must already have original resource readback and live guidance.
        # Do not idle the second model behind a still-running original verifier.
        admitted=proof_ok and any(official_score_valid(d) for d in outcomes) and all(mechanics)
        if not admitted:
            state['phase']='waiting_pilot_mechanics';write(QUEUE,state);time.sleep(15);continue
        state['phase']='full86_pairs_running'
        active=Counter((r['endpoint'],r['arm']) for r in state['rows'] if r['phase']=='driver_started')
        pause_path=ART/'prefix_value_paused_endpoints_round129_20261016.json'
        paused=json.loads(pause_path.read_text()) if pause_path.exists() else {}
        native_queue=ART/'tb21_queue_qwen35_prefix_native_baseline_round129_20261016.json'
        native_rows=json.loads(native_queue.read_text())['rows'] if native_queue.exists() else []
        native_pending={r['endpoint'] for r in native_rows if r['phase']!='driver_terminal'}
        auxiliary_paths=[ART/'learned_prefix_value_features_prefill_round133_20261016/state.json',ART/'dense_prefix_value_round135_20261016/state.json']
        auxiliaries=[json.loads(p.read_text()) for p in auxiliary_paths if p.exists()]
        auxiliary_pending=any(a.get('phase') in ('waiting_patched_service','waiting_shared_slot','collecting_fixed_features') for a in auxiliaries)
        ready_endpoints={endpoint for endpoint in ENDPOINTS if endpoint not in paused and endpoint_ready(endpoint)}
        for row in state['rows']:
            if row['endpoint'] not in ready_endpoints:continue
            limit=4
            # Stay within the registered caps while allowing the native control
            # two full-pool slots and one temporary auxiliary validation slot.
            if row['arm']=='process_zero' and row['endpoint'] in native_pending:limit=2
            if row['arm']=='process_value' and row['endpoint']==ENDPOINTS[1] and auxiliary_pending:limit=3
            if row['phase']!='registered' or active[row['endpoint'],row['arm']]>=limit:continue
            if not Path(row['archive_ready_file']).exists():continue
            with (ROOT/'logs'/(row['name']+'.log')).open('x') as stream:
                child=subprocess.Popen([PYTHON,str(SOURCE/'scripts'/Path(__file__).name),'--trial',row['name']],cwd=SOURCE,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
            row.update(phase='driver_started',pid=child.pid);active[row['endpoint'],row['arm']]+=1
        state['updated_at']=stamp();write(QUEUE,state);analyze()
        if all(r['phase']=='driver_terminal' for r in state['rows']):
            state.update(phase='terminal',finished_at=stamp());write(QUEUE,state);return
        time.sleep(15)


async def trial(name):
    sys.path[:0]=[str(SOURCE),str(ROOT),'/cpfs01/pnx/terminal-bench-2-1']
    from scripts import tb21_two_machine_round68 as driver
    driver.SOURCE,driver.MANIFEST=SOURCE,MANIFEST
    await driver.trial(name)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--schedule',action='store_true');p.add_argument('--resume',action='store_true');p.add_argument('--analyze',action='store_true');p.add_argument('--trial');a=p.parse_args()
    if a.prepare:print(json.dumps(dict(trials=len(prepare()['rows']))))
    elif a.schedule or a.resume:schedule(a.resume)
    elif a.analyze:print(json.dumps(analyze(),indent=2))
    elif a.trial:asyncio.run(trial(a.trial))
