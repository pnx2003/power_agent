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
TAG='qwen35_prefix_native_baseline_round129_20261016'
ART=ROOT/'artifacts'
SOURCE=ART/('tb21_source_'+TAG)
MANIFEST=ART/('tb21_manifest_'+TAG+'.json')
QUEUE=ART/('tb21_queue_'+TAG+'.json')
REPORT=ART/('tb21_analysis_'+TAG+'.json')
PYTHON='/cpfs01/pnx/miniconda3/envs/tb2.1/bin/python'
ARMS=['base80k']
DEV_TASKS=['portfolio-optimization','multi-source-data-merger','pytorch-model-recovery']
TASKS=sorted(json.loads((ART/'tb21_full80k_manifest_qwen35_round90_20261014.json').read_text())['tasks'])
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
    full=json.loads((ART/'tb21_manifest_qwen35_prefix_value_full_round128_20261016.json').read_text())
    pilot=json.loads((ART/'tb21_manifest_qwen35_prefix_value_round127_20261016.json').read_text())
    shutil.copytree(original['source_snapshot'],SOURCE,ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copyfile(ROOT/'power_agent/execution_archive_environment_round126.py',SOURCE/'power_agent/execution_archive_environment_round126.py')
    shutil.copyfile(Path(__file__),SOURCE/'scripts'/Path(__file__).name)
    configs=ART/('tb21_configs_'+TAG);configs.mkdir();rows=[]
    from harbor.models.trial.config import TrialConfig
    for task in TASKS:
        old=next(r for r in original['rows'] if r['task']==task and r['arm']=='base80k' and r['stage']=='full89')
        counterpart=next(r for r in full['rows']+pilot['rows'] if r['task']==task)
        endpoint=counterpart['endpoint'];host='local' if '127.0.0.1' in endpoint else 'remote147'
        cfg=json.loads(Path(old['configuration']).read_text());other=json.loads(Path(counterpart['configuration']).read_text())
        name=f'tb21-base80k-{task}-{host}-{TAG}'
        cfg.update(trial_name=name,trials_dir=str(ART/('tb21_trials_'+TAG)))
        cfg['agent'].update(name='tb21-fresh-native-baseline-round129',import_path='power_agent.full_action_semantic_sampling_round84:FullActionSemanticTB21Agent',concurrency_group=name)
        cfg['agent']['kwargs'].update(experiment_arm='base80k',api_base=endpoint,sampling_seed=2026106101,repair_index_path=str(SOURCE/'repair_memory.json'),experience_index_path=str(SOURCE/'compiled_training_experience.json'))
        cfg['environment']=other['environment'];TrialConfig.model_validate(cfg)
        config=configs/(name+'.json');write(config,cfg)
        rows.append(dict(name=name,task=task,arm='base80k',endpoint=endpoint,seed=2026106101,pool='full',stage='fresh_native89',configuration=str(config),outcome=str(Path(cfg['trials_dir'])/name/'outcome.json'),archive_ready_file=counterpart.get('archive_ready_file'),phase='registered'))
    record=dict(registered_at=stamp(),rows=rows,tasks=TASKS,arms=ARMS,source_snapshot=str(SOURCE),model='Qwen3.5-35B-A3B',reply_cap=80000,seed=2026106101,
        endpoints=ENDPOINTS,TP_per_endpoint=8,per_endpoint_actor_limit=2,shared_endpoint_cap=8,
        method='Fresh ordinary native T1 full replies; no value calls, no sparse top8 truncation, no second candidate.',
        pilot_manifest=str(ART/'tb21_manifest_qwen35_prefix_value_round127_20261016.json'),
        added_after_one_development_grade=True,reason='Measure absolute utility against ordinary generation, in addition to the matched-overhead zero-strength control.',
        limitations=['Supplemental baseline registered after first development result; no method parameter or task selection changed.', 'Original resources, original timeouts and same-task endpoint match the value study.', 'Per-endpoint2 native actors leave full-pool capacity for the matched control; the shared cap is8.'])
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
    else:state=dict(pid=os.getpid(),phase='running_fresh_native89',started_at=stamp(),rows=m['rows'])
    while True:
        for row in state['rows']:
            if row['phase']=='driver_started' and not process_live(row['pid']):row['phase']='driver_terminal'
        active=Counter(r['endpoint'] for r in state['rows'] if r['phase']=='driver_started')
        pause_path=ART/'prefix_value_paused_endpoints_round129_20261016.json'
        paused=json.loads(pause_path.read_text()) if pause_path.exists() else {}
        ready_endpoints={endpoint for endpoint in ENDPOINTS if endpoint not in paused and endpoint_ready(endpoint)}
        for row in state['rows']:
            if row['endpoint'] not in ready_endpoints:continue
            if row['phase']!='registered' or active[row['endpoint']]>=2:continue
            if row.get('archive_ready_file') and not Path(row['archive_ready_file']).exists():continue
            with (ROOT/'logs'/(row['name']+'.log')).open('x') as stream:
                child=subprocess.Popen([PYTHON,str(SOURCE/'scripts'/Path(__file__).name),'--trial',row['name']],cwd=SOURCE,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
            row.update(phase='driver_started',pid=child.pid);active[row['endpoint']]+=1
        state['updated_at']=stamp();write(QUEUE,state);analyze()
        if all(r['phase']=='driver_terminal' for r in state['rows']):state.update(phase='terminal',finished_at=stamp());write(QUEUE,state);return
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
