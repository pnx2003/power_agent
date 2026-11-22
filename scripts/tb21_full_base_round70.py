"""Complete matched 89-task base without repeating the fixed12 screen."""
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
import tomllib

ROOT=Path('/cpfs01/pnx/power_agent')
TAG='round70_20261013'
SOURCE=ROOT/'artifacts'/('tb21_full_base_source_'+TAG)
MANIFEST=ROOT/'artifacts'/('tb21_full_base_manifest_'+TAG+'.json')
STATE=ROOT/'artifacts'/('tb21_full_base_queue_'+TAG+'.json')
PYTHON='/cpfs01/pnx/miniconda3/envs/tb2.1/bin/python'


def prepare():
    if MANIFEST.exists():return json.loads(MANIFEST.read_text())
    prior=json.loads((ROOT/'artifacts/tb21_two_machine_manifest_round68_20261013.json').read_text())
    old_source=Path(prior['source_snapshot'])
    shutil.copytree(old_source,SOURCE,ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copyfile(Path(__file__),SOURCE/'scripts'/Path(__file__).name)
    tasks=Path('/cpfs01/pnx/terminal-bench-2-1/tasks')
    all_tasks=sorted(p.parent.name for p in tasks.glob('*/task.toml'))
    baseline={r['task']:r for r in prior['rows']if r['stage']=='screen12'and r['arm']=='base'}
    template=json.loads(Path(next(iter(baseline.values()))['configuration']).read_text())
    configs=ROOT/'artifacts'/('tb21_full_base_configs_'+TAG);configs.mkdir()
    trials=ROOT/'artifacts'/('tb21_full_base_trials_'+TAG)
    endpoints=['http://127.0.0.1:18600/v1','http://109.22.128.145:18600/v1']
    rows=[];index=0
    for task in all_tasks:
        if task in baseline:
            rows.append(dict(baseline[task],phase='reused_identical_base',reused=True));continue
        endpoint=endpoints[index%2];index+=1
        host='local'if endpoint==endpoints[0]else'remote145'
        name=f'tb21-base-{task}-{host}-seed2026106101-{TAG}'
        config=json.loads(json.dumps(template));spec=tomllib.loads((tasks/task/'task.toml').read_text())
        config.update(task=dict(path=str(tasks/task)),trial_name=name,trials_dir=str(trials))
        config['agent']['concurrency_group']=name
        config['agent']['kwargs'].update(api_base=endpoint,experience_index_path=str(SOURCE/'compiled_training_experience.json'),sampling_budget_sec=spec['agent']['timeout_sec'],sampling_boundary_reserve_sec=min(90,spec['agent']['timeout_sec']/10))
        path=configs/(name+'.json');path.write_text(json.dumps(config,indent=2)+'\n')
        public=SOURCE/'task_public_inputs'/task;public.mkdir(parents=True,exist_ok=True)
        for filename in('instruction.md','task.toml'):shutil.copyfile(tasks/task/filename,public/filename)
        rows.append(dict(name=name,task=task,arm='base',seed=2026106101,endpoint=endpoint,pool='full',stage='full89',configuration=str(path),outcome=str(trials/name/'outcome.json'),phase='registered',reused=False))
    equal=all(p.read_bytes()==(SOURCE/p.relative_to(old_source)).read_bytes()for folder in('power_agent','scripts')for p in(old_source/folder).glob('*.py'))
    if not equal:raise RuntimeError('Matched base generation/resource code changed')
    record=dict(tasks=all_tasks,rows=rows,source_snapshot=str(SOURCE),base_screen_manifest=str(ROOT/'artifacts/tb21_two_machine_manifest_round68_20261013.json'),same_policy_code_byte_equal=equal,same_seed_model_caps_original_task_resources=True,new_runs=77,reused_identical_screen_runs=12,output_cap=16384,paired_methods_must_use_each_base_row_endpoint=True,max_per_endpoint_full_pool=4,validation_pool_unchanged=4,Fable_calls=0)
    MANIFEST.write_text(json.dumps(record,indent=2)+'\n');return record


async def trial(name):
    sys.path[:0]=[str(SOURCE),str(ROOT),'/cpfs01/pnx/terminal-bench-2-1']
    from scripts import tb21_two_machine_round68 as driver
    driver.SOURCE=SOURCE;driver.MANIFEST=MANIFEST
    await driver.trial(name)


def schedule():
    if STATE.exists():raise RuntimeError('Preserve existing full-base coordinator')
    manifest=json.loads(MANIFEST.read_text());rows=manifest['rows'];children=[]
    state=dict(pid=os.getpid(),phase='matched_full89_base_running',rows=rows)
    while True:
        for p,row in children:
            if p.poll()is not None:row.update(phase='driver_terminal',exit_code=p.returncode)
        active=Counter(row['endpoint']for p,row in children if p.poll()is None)
        for row in rows:
            if row['phase']!='registered'or active[row['endpoint']]>=4:continue
            log=ROOT/'logs'/(row['name']+'.log')
            with log.open('x')as stream:
                p=subprocess.Popen([PYTHON,str(SOURCE/'scripts'/Path(__file__).name),'--trial',row['name']],cwd=SOURCE,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
            row.update(phase='driver_started',pid=p.pid,log=str(log));children.append((p,row));active[row['endpoint']]+=1
        temporary=STATE.with_suffix('.tmp');temporary.write_text(json.dumps(state,indent=2)+'\n');temporary.replace(STATE)
        if all(row['phase']in('driver_terminal','reused_identical_base')for row in rows):
            state['phase']='terminal_full89_base';STATE.write_text(json.dumps(state,indent=2)+'\n');return
        time.sleep(15)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--prepare',action='store_true');parser.add_argument('--schedule',action='store_true');parser.add_argument('--trial');args=parser.parse_args()
    if args.prepare:print(json.dumps(dict(tasks=len(prepare()['rows']),new_runs=77)))
    elif args.schedule:schedule()
    elif args.trial:asyncio.run(trial(args.trial))
