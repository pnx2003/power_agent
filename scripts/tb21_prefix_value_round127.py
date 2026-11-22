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

ROOT=Path('/cpfs01/pnx/power_agent')
sys.path[:0]=[str(ROOT),'/cpfs01/pnx/terminal-bench-2-1']
from scripts.shared_endpoint_actor_reservations import process_live
from scripts.tb21_full80k_round84 import official_score_valid
from scripts.tb21_grounded_repair_round73 import write
TAG='qwen35_prefix_value_round127_20261016'
ART=ROOT/'artifacts'
SOURCE=ART/('tb21_source_'+TAG)
MANIFEST=ART/('tb21_manifest_'+TAG+'.json')
QUEUE=ART/('tb21_queue_'+TAG+'.json')
REPORT=ART/('tb21_analysis_'+TAG+'.json')
PYTHON='/cpfs01/pnx/miniconda3/envs/tb2.1/bin/python'
ARMS=['process_zero','process_value']
TASKS=['portfolio-optimization','multi-source-data-merger','pytorch-model-recovery']

def stamp():return datetime.now(timezone.utc).isoformat()


def prepare():
    if MANIFEST.exists(): return json.loads(MANIFEST.read_text())
    proof=json.loads((ART/'prefix_value_native_proof_round127_20261016.json').read_text())
    if not proof['passed']:raise RuntimeError('Native prefix-value interface proof has not passed')
    prior=json.loads((ART/'tb21_manifest_qwen35_execution_branch_round126_20261015.json').read_text())
    shutil.copytree(prior['source_snapshot'],SOURCE,ignore=shutil.ignore_patterns('__pycache__'))
    for filename in ['prefix_value_decoding_round127.py','execution_archive_environment_round126.py']:
        shutil.copyfile(ROOT/'power_agent'/filename,SOURCE/'power_agent'/filename)
    shutil.copyfile(Path(__file__),SOURCE/'scripts'/Path(__file__).name)
    path=SOURCE/'scripts/tb21_two_machine_round68.py'
    text=path.read_text()
    text,count=re.subn(r'from power_agent\.\w+ import \w+ as TB21LocalSamplingAgent',
        'from power_agent.prefix_value_decoding_round127 import PrefixValueAgent as TB21LocalSamplingAgent',text)
    assert count==1
    old="""                    if isinstance(data, list) and len(data) == 1:
                        data = data[0]
                    usage = data.get('meta_info') or data.get('usage') or {}"""
    new="""                    if isinstance(data, list):
                        rows = [d.get('meta_info') or d.get('usage') or {} for d in data]
                        usage = dict(prompt_tokens=sum(r['prompt_tokens'] for r in rows),
                            completion_tokens=sum(r['completion_tokens'] for r in rows),
                            cached_tokens=sum(r.get('cached_tokens',0) for r in rows), rows=rows)
                    else:
                        usage = data.get('meta_info') or data.get('usage') or {}"""
    assert old in text
    path.write_text(text.replace(old,new))
    configs=ART/('tb21_configs_'+TAG);configs.mkdir()
    rows=[]
    from harbor.models.trial.config import TrialConfig
    for task in TASKS:
        old=next(r for r in prior['rows'] if r['task']==task and r['arm']=='public_feedback')
        for arm in ARMS:
            cfg=json.loads(Path(old['configuration']).read_text())
            name=f'tb21-{arm}-{task}-{TAG}'
            cfg.update(trial_name=name,trials_dir=str(ART/('tb21_trials_'+TAG)))
            cfg['agent'].update(name='tb21-single-path-prefix-value-round127',
                import_path='power_agent.prefix_value_decoding_round127:PrefixValueAgent',concurrency_group=name)
            kw=cfg['agent']['kwargs']
            for key in ['probe_task','probe_program','branch_horizon','resample_beta','confidence_power_alpha']:kw.pop(key,None)
            kw.update(experiment_arm=arm,repair_index_path=str(SOURCE/'repair_memory.json'),experience_index_path=str(SOURCE/'compiled_training_experience.json'))
            assert kw['llm_kwargs']['max_tokens']==80000 and kw['sampling_seed']==2026106101
            TrialConfig.model_validate(cfg)
            config=configs/(name+'.json');write(config,cfg)
            rows.append(dict(name=name,task=task,arm=arm,seed=kw['sampling_seed'],endpoint=kw['api_base'],
                pool='full' if arm=='process_zero' else 'validation',stage='development3',configuration=str(config),
                outcome=str(Path(cfg['trials_dir'])/name/'outcome.json'),phase='registered'))
    record=dict(registered_at=stamp(),rows=rows,tasks=TASKS,arms=ARMS,source_snapshot=str(SOURCE),
        model='Qwen3.5-35B-A3B',TP=8,reply_cap=80000,seed=2026106101,per_arm_actor_limit=4,global_actor_limit=8,
        method='Single path; after each 256 native T1 tokens, query top8 next-token probabilities using prefill only, evaluate the eight one-token extensions using frozen Qwen A/B process value, sample once from p(v)*exp(4*V(prefix+v)), append that token and continue. No alternative tails or executions.',
        control='Same segmentation, top8 support and all value calls, beta=0; no value influence on selection.',
        value_scope='Task, last three public tool observations (3000 chars each), last2048 tokens of unfinished current response; uncalibrated conditional A/B likelihood.',
        hidden_tests_used_online=False,online_task_specific_probes=False,full_candidates_or_environment_branches_selected=False,
        source_of_official_outcomes='Post-run evaluation only',
        native_interface_proof=str(ART/'prefix_value_native_proof_round127_20261016.json'),
        limitations=['Three already inspected development tasks; no generalization claim.',
            'Sparse next-token guide, not all-token control or exact RL.',
            'Top8 truncation at guidance sites is shared with the control; no full-vocabulary support claim.',
            'Self-critic conditional label probability is a surrogate, not calibrated success value.',
            'Original task time includes every native block, value prefill and environment operation.',
            'Locally sampled tokens are committed from real logits and reported separately from physical generated tokens.'])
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
    else:state=dict(pid=os.getpid(),phase='running',started_at=stamp(),rows=m['rows'])
    while True:
        for row in state['rows']:
            if row['phase']=='driver_started' and not process_live(row['pid']):row['phase']='driver_terminal'
        first=[r for r in state['rows'] if r['task']==TASKS[0]]
        first_done=all(r['phase']=='driver_terminal' for r in first)
        if first_done:
            if not all(official_score_valid(json.loads(Path(r['outcome']).read_text())) for r in first):
                state['phase']='first_task_incomplete';write(QUEUE,state);analyze();return
        active=Counter(r['arm'] for r in state['rows'] if r['phase']=='driver_started')
        for row in state['rows']:
            if row['phase']!='registered' or active[row['arm']]>=4 or sum(active.values())>=8:continue
            if row['task']!=TASKS[0] and not first_done:continue
            with (ROOT/'logs'/(row['name']+'.log')).open('x') as stream:
                child=subprocess.Popen([PYTHON,str(SOURCE/'scripts'/Path(__file__).name),'--trial',row['name']],cwd=SOURCE,
                    stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
            row.update(phase='driver_started',pid=child.pid);active[row['arm']]+=1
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
