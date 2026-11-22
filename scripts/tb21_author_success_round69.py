"""Prospective source-quality ablation with unchanged generation and resources."""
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
TAG='round69_20261013'
SOURCE=ROOT/'artifacts'/('tb21_author_success_source_'+TAG)
MANIFEST=ROOT/'artifacts'/('tb21_author_success_manifest_'+TAG+'.json')
STATE=ROOT/'artifacts'/('tb21_author_success_queue_'+TAG+'.json')
PYTHON='/cpfs01/pnx/miniconda3/envs/tb2.1/bin/python'


def prepare():
    if MANIFEST.exists():return json.loads(MANIFEST.read_text())
    previous=json.loads((ROOT/'artifacts/tb21_two_machine_manifest_round68_20261013.json').read_text())
    prior_source=Path(previous['source_snapshot'])
    shutil.copytree(prior_source,SOURCE,ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copyfile(Path(__file__),SOURCE/'scripts'/Path(__file__).name)
    original=json.loads((prior_source/'compiled_training_experience.json').read_text())
    filtered=json.loads((ROOT/'artifacts/compiled_author_success_experience_round67_20261013.json').read_text())
    memory=SOURCE/'compiled_training_experience.json'
    memory.write_text(json.dumps(filtered,indent=2,ensure_ascii=False)+'\n')
    before={r['task']:r['guide']for r in original['records']}
    after={r['task']:r['guide']for r in filtered['records']}
    configs=ROOT/'artifacts'/('tb21_author_success_configs_'+TAG);configs.mkdir()
    trials=ROOT/'artifacts'/('tb21_author_success_trials_'+TAG)
    rows=[]
    for task in previous['tasks']:
        control=next(row for row in previous['rows']if row['task']==task and row['stage']=='screen12'and row['arm']=='ratio128')
        row=dict(control,arm='ratio128_author_success',matched_mixed_memory=control['outcome'])
        if before[task]==after[task]:
            row.update(phase='unchanged_policy_reuse',reused_exact_policy=True)
        else:
            name=control['name'].replace('ratio128','ratio128_author_success').replace('round68','round69')
            config=json.loads(Path(control['configuration']).read_text())
            config.update(trial_name=name,trials_dir=str(trials))
            config['agent']['concurrency_group']=name
            config['agent']['kwargs']['experience_index_path']=str(memory)
            path=configs/(name+'.json');path.write_text(json.dumps(config,indent=2)+'\n')
            row.update(name=name,configuration=str(path),outcome=str(trials/name/'outcome.json'),phase='registered',reused_exact_policy=False)
        rows.append(row)
    equal=all(p.read_bytes()==(SOURCE/p.relative_to(prior_source)).read_bytes()for folder in('power_agent','scripts')for p in(prior_source/folder).glob('*.py'))
    if not equal:raise RuntimeError('Source quality ablation changes common policy code')
    record=dict(tasks=previous['tasks'],rows=rows,source_snapshot=str(SOURCE),reference_manifest=str(ROOT/'artifacts/tb21_two_machine_manifest_round68_20261013.json'),source_quality='Author-success subset; not locally reverified.',changed_cells=sum(not row['reused_exact_policy']for row in rows),same_generation_resource_code_byte_equal=equal,unchanged_policy_scores_reused_only_with_identical_guide=True,other_model_budget_seed_endpoint_task_settings_identical=True,screen_development_not_holdout=True,Fable_calls=0)
    MANIFEST.write_text(json.dumps(record,indent=2)+'\n');return record


async def trial(name):
    sys.path[:0]=[str(SOURCE),str(ROOT),'/cpfs01/pnx/terminal-bench-2-1']
    from scripts import tb21_two_machine_round68 as driver
    driver.SOURCE=SOURCE;driver.MANIFEST=MANIFEST
    await driver.trial(name)


def schedule():
    if STATE.exists():raise RuntimeError('Preserve existing quality-ablation queue')
    manifest=json.loads(MANIFEST.read_text());rows=manifest['rows'];children=[]
    state=dict(pid=os.getpid(),phase='wait_shared_validation_slots',rows=rows)
    while True:
        reference=json.loads(Path(manifest['reference_manifest']).read_text())
        probes=[]
        for row in reference['rows']:
            if row['stage']!='qualification':continue
            path=Path(row['outcome'])
            probes.append(json.loads(path.read_text())if path.exists()else{})
        if not all(probe.get('phase')=='terminal'for probe in probes):
            state['phase']='waiting_common_end_to_end_qualification'
            STATE.write_text(json.dumps(state,indent=2)+'\n');time.sleep(15);continue
        if not all(probe.get('actual_resources_verified')and probe.get('output_charge_verified')and probe.get('cleanup_complete')for probe in probes):
            state['phase']='common_qualification_failed';STATE.write_text(json.dumps(state,indent=2)+'\n');return
        state['phase']='shared_validation_slots_running'
        for p,row in children:
            if p.poll()is not None:row.update(phase='driver_terminal',exit_code=p.returncode)
        active=Counter(row['endpoint']for p,row in children if p.poll()is None)
        for row in rows:
            if row['phase']!='registered'or active[row['endpoint']]>=1:continue
            log=ROOT/'logs'/(row['name']+'.log')
            with log.open('x')as stream:
                p=subprocess.Popen([PYTHON,str(SOURCE/'scripts'/Path(__file__).name),'--trial',row['name']],cwd=SOURCE,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
            row.update(phase='driver_started',pid=p.pid,log=str(log));children.append((p,row));active[row['endpoint']]+=1
        STATE.write_text(json.dumps(state,indent=2)+'\n')
        if all(row['phase']in('driver_terminal','unchanged_policy_reuse')for row in rows):
            state['phase']='terminal_quality_ablation';STATE.write_text(json.dumps(state,indent=2)+'\n');return
        time.sleep(15)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--prepare',action='store_true');parser.add_argument('--schedule',action='store_true');parser.add_argument('--trial');args=parser.parse_args()
    if args.prepare:print(json.dumps(dict(changed_cells=prepare()['changed_cells'],launched=False)))
    elif args.schedule:schedule()
    elif args.trial:asyncio.run(trial(args.trial))
