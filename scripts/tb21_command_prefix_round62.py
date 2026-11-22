"""Prospective command-prefix variant with unchanged round61 controls."""
import argparse
import asyncio
from collections import Counter
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT=Path('/cpfs01/pnx/power_agent')
TAG='round62_20261013'
SOURCE=ROOT/'artifacts'/('tb21_command_prefix_source_'+TAG)
MANIFEST=ROOT/'artifacts'/('tb21_command_prefix_manifest_'+TAG+'.json')
STATE=ROOT/'artifacts'/('tb21_command_prefix_queue_'+TAG+'.json')
PYTHON='/cpfs01/pnx/miniconda3/envs/tb2.1/bin/python'


def prepare():
    if MANIFEST.exists():
        return json.loads(MANIFEST.read_text())
    proof=json.loads((ROOT/'artifacts/tb21_command_prefix_native_proof_round62_20261013.json').read_text())
    if not proof['passed']:
        raise RuntimeError('Joint native schema/MH/continuation proof failed')
    prior=json.loads((ROOT/'artifacts/tb21_expanded_manifest_round61_20261013.json').read_text())
    shutil.copytree(prior['source_snapshot'],SOURCE,ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copyfile(ROOT/'power_agent/tb21_command_prefix_round62.py',SOURCE/'power_agent/tb21_command_prefix_round62.py')
    shutil.copyfile(Path(__file__),SOURCE/'scripts'/Path(__file__).name)
    configs=ROOT/'artifacts'/('tb21_command_prefix_configs_'+TAG);configs.mkdir()
    trials=ROOT/'artifacts'/('tb21_command_prefix_trials_'+TAG)
    rows=[]
    for task in prior['screen_tasks']:
        old=next(r for r in prior['rows']if r['task']==task and r['arm']=='prefill')
        config=json.loads(Path(old['configuration']).read_text())
        name=f'tb21-prefill_mh128-{task}-seed{old["seed"]}-{TAG}'
        config.update(trial_name=name,trials_dir=str(trials))
        config['agent'].update(name='tb21-command-prefix-power-round62',
            import_path='power_agent.tb21_command_prefix_round62:CommandPrefixPowerAgent',concurrency_group=name)
        config['agent']['kwargs'].update(experiment_arm='prefill_mh128',
            experience_index_path=str(SOURCE/'compiled_training_experience.json'))
        path=configs/(name+'.json');path.write_text(json.dumps(config,indent=2)+'\n')
        rows.append(dict(name=name,task=task,arm='prefill_mh128',seed=old['seed'],endpoint=old['endpoint'],
            configuration=str(path),outcome=str(trials/name/'outcome.json'),pool='validation',phase='registered',
            matched_prefill_control=old['outcome'],matched_base_control=next(r['outcome']for r in prior['rows']if r['task']==task and r['arm']=='base')))
    manifest=dict(source_snapshot=str(SOURCE),rows=rows,original_control_manifest=str(ROOT/'artifacts/tb21_expanded_manifest_round61_20261013.json'),
        tasks=prior['screen_tasks'],seed=rows[0]['seed'],same_model_budget_task_deadlines=True,
        input_schema_only_change_relative_to_mh128=True,local_prefix_MH_only_change_relative_to_prefill=True,
        actor_source_common_files_byte_equal=True,selective_reruns=False,development_variant_not_confirmation=True,
        pending_validation_quota_shared_with_round61=True,qualification_reward_not_a_gate=True,Fable_calls=0)
    for p in(Path(prior['source_snapshot'])/'power_agent').glob('*.py'):
        if p.read_bytes()!=(SOURCE/'power_agent'/p.name).read_bytes():
            raise RuntimeError('Common actor source changed')
    MANIFEST.write_text(json.dumps(manifest,indent=2)+'\n');return manifest


async def trial(name):
    sys.path[:0]=[str(SOURCE),str(ROOT),'/cpfs01/pnx/terminal-bench-2-1']
    from scripts import tb21_expanded_round61 as driver
    driver.SOURCE=SOURCE
    driver.MANIFEST=MANIFEST
    await driver.trial(name)


def schedule():
    if STATE.exists():raise RuntimeError('Preserve attempted variant queue')
    manifest=json.loads(MANIFEST.read_text());rows=manifest['rows'];children=[]
    # One pending worker per endpoint; both share the existing validation pool.
    first=next(r for r in rows if r['task']=='openssl-selfsigned-cert')
    rows.remove(first);rows.insert(0,first);qualified=False
    state=dict(pid=os.getpid(),phase='qualification_waiting_validation_slot',rows=rows)
    while True:
        for p,r in children:
            if p.poll()is not None:r.update(phase='driver_terminal',exit_code=p.returncode)
        if first['phase']=='driver_terminal'and not qualified:
            p=Path(first['outcome']);o=json.loads(p.read_text())if p.exists()else{}
            qualified=o.get('output_charge_verified')is True and o.get('cleanup_complete')is True and o.get('raw_reward')in(0,1)
            if not qualified:
                state['phase']='qualification_failed_preserve_remaining';STATE.write_text(json.dumps(state,indent=2));return
            state['phase']='fixed24_running'
        active=Counter(r['endpoint']for p,r in children if p.poll()is None)
        for r in rows:
            if r['phase']!='registered'or active[r['endpoint']]>=1 or (not qualified and r is not first):continue
            log=ROOT/'logs'/(r['name']+'.log')
            with log.open('x')as stream:
                p=subprocess.Popen([PYTHON,str(SOURCE/'scripts'/Path(__file__).name),'--trial',r['name']],cwd=SOURCE,
                    stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
            r.update(phase='driver_started',pid=p.pid,log=str(log));children.append((p,r));active[r['endpoint']]+=1
        STATE.write_text(json.dumps(state,indent=2)+'\n')
        if all(r['phase']=='driver_terminal'for r in rows):
            state['phase']='terminal';STATE.write_text(json.dumps(state,indent=2)+'\n');return
        time.sleep(15)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--prepare',action='store_true');parser.add_argument('--schedule',action='store_true');parser.add_argument('--trial')
    args=parser.parse_args()
    if args.prepare:print(json.dumps(dict(cells=len(prepare()['rows']),launched=False)))
    elif args.schedule:schedule()
    elif args.trial:asyncio.run(trial(args.trial))
