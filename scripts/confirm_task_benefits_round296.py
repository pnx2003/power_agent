"""Same-host independent repetitions of the original three policies on four tasks."""
import argparse
import asyncio
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
ROOT=Path('/cpfs01/pnx/power_agent');ART=ROOT/'artifacts';TAG='sampling_benefit_repeats_round296_20261018'
SOURCE=ART/('tb21_source_'+TAG);DEST=ART/TAG;MANIFEST=ART/f'tb21_manifest_{TAG}.json'
PYTHON='/cpfs01/pnx/miniconda3/envs/tb2.1/bin/python'
PREVIOUS='qwen35_two_methods_seven_hosts_round285_20261018'
TASKS=['custom-memory-heap-crash','distribution-search','sqlite-with-gcov','tune-mjcf'];ARMS=['native_stats','length_thought_native','native_screen_feedback_recipe']
HOSTS=[f'http://109.22.128.{n}:18600/v1' for n in [162,148,147,157,161,144,150]]+['http://127.0.0.1:18610/v1']
sys.path[:0]=[str(ROOT),'/cpfs01/pnx/terminal-bench-2-1']
from scripts.refill_missing_scores_round289 import read,write,now


def prepare():
    assert not MANIFEST.exists(),'Preserve registered repetitions'
    old=read(ART/f'tb21_manifest_{PREVIOUS}.json');native=read(ART/'tb21_full80k_manifest_qwen35_round90_20261014.json')
    SOURCE.mkdir(parents=True);DEST.mkdir(exist_ok=True);shutil.copyfile(__file__,SOURCE/Path(__file__).name)
    origins={}
    for key,source in [('native_stats',native['source_snapshot']),('methods',old['source_snapshot'])]:
        target=SOURCE/'origins'/key;shutil.copytree(source,target,ignore=shutil.ignore_patterns('__pycache__'))
        shutil.copyfile(Path(old['source_snapshot'])/'scripts/tb21_two_machine_round68.py',target/'scripts/confirm_driver296.py')
        shutil.copyfile(ROOT/'scripts/infra_support_round289.py',target/'scripts/infra_support_round289.py')
        if not (target/'power_agent/execution_archive_environment_round126.py').exists():shutil.copyfile(ROOT/'power_agent/execution_archive_environment_round126.py',target/'power_agent/execution_archive_environment_round126.py')
        origins[key]=target
    from harbor.models.trial.config import TrialConfig
    rows=[]
    for index,task in enumerate(TASKS):
        for repeat in range(2):
            endpoint=HOSTS[index*2+repeat]
            for arm in ARMS:
                previous=next(r for r in (native if arm=='native_stats' else old)['rows'] if r['task']==task and r['arm']==('base80k' if arm=='native_stats' else arm) and r.get('stage')!='qualification')
                target=origins['native_stats' if arm=='native_stats' else 'methods'];c=read(previous['configuration'])
                name=f'tb21-{arm}-{task}-repeat{repeat}-{TAG}';seed=2026102951+repeat
                c.update(trial_name=name,trials_dir=str(ART/f'tb21_trials_{TAG}'))
                c['agent']['concurrency_group']=name;c['agent']['kwargs'].update(api_base=endpoint,sampling_seed=seed,
                    repair_index_path=str(target/'repair_memory.json'),experience_index_path=str(target/'compiled_training_experience.json'))
                transport=read(next(r for r in old['rows'] if r['task']==task)['configuration'])['environment']
                c['environment']=transport;c['environment']['import_path']='scripts.infra_support_round289:RefillEnvironment';c['environment']['kwargs']['infrastructure_task']=task
                TrialConfig.model_validate(c)
                path=ART/f'tb21_configs_{TAG}'/(name+'.json');write(path,c)
                rows.append(dict(name=name,task=task,arm=arm,repeat=repeat,endpoint=endpoint,seed=seed,pool='mechanism-repeats',
                    configuration=str(path),outcome=str(Path(c['trials_dir'])/name/'outcome.json'),policy_source=str(target),original_configuration=previous['configuration']))
    write(MANIFEST,dict(at=now(),rows=rows,tasks=TASKS,arms=ARMS,source_snapshot=str(SOURCE),planned=24,
        independent_repeats=2,request_sampling_seed=None,original_policies_byte_copied=True,same_task_repeat_host_for_all_arms=True,
        baseline_label='Fresh narrow confirmation controls; separate from original round90 main table.',
        scope='Four retrospectively selected complementary tasks, two fresh independent repetitions each. Preliminary reproducibility evidence, not independent task generalization or proof from a single win. All attempts and costs retained, no outcome-based reruns.',
        main_round90_and_original16_unchanged=True,whole_reply_cap=80000,original_resources_and_timeouts=True))
    print('Registered 24 repetitions, including8 narrowly scoped native controls.')


async def trial(name):
    row=next(r for r in read(MANIFEST)['rows'] if r['name']==name);source=Path(row['policy_source'])
    sys.path[:0]=[str(source),str(ROOT),'/cpfs01/pnx/terminal-bench-2-1']
    from scripts.infra_support_round289 import install_unicode_rejection
    install_unicode_rejection()
    try:
        from power_agent.publication_trace_round186 import install_final_only_publication_dump
        install_final_only_publication_dump()
    except ModuleNotFoundError:pass
    spec=importlib.util.spec_from_file_location('confirm_driver296',source/'scripts/confirm_driver296.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    module.SOURCE=source;module.MANIFEST=MANIFEST
    await module.trial(name)


def analyze():
    from scripts import validate_two_sampling_methods_round285 as helper
    rows=[]
    for row in read(MANIFEST)['rows']:rows.append(dict(row,**helper.outcome_summary(row['outcome']),seconds=helper.elapsed_seconds(row['outcome'])))
    controls={(r['task'],r['repeat']):r for r in rows if r['arm']=='native_stats' and r['valid']};arms={}
    costrows=[dict(r,task=r['task']+'/repeat'+str(r['repeat'])) for r in rows]
    for arm in ARMS:
        selected=[r for r in rows if r['arm']==arm];pairs=[(r,controls[r['task'],r['repeat']]) for r in selected if r['valid'] and (r['task'],r['repeat']) in controls]
        arms[arm]=dict(planned=8,terminal=sum(r['phase']=='terminal' for r in selected),valid=sum(r['valid'] for r in selected),successes=sum(r['valid'] and r['reward']==1 for r in selected),
            paired=dict(pairs=len(pairs),candidate_successes=sum(a['reward']==1 for a,b in pairs),native_successes=sum(b['reward']==1 for a,b in pairs),wins=sum(a['reward']>b['reward'] for a,b in pairs),losses=sum(a['reward']<b['reward'] for a,b in pairs)),
            per_task={t:[dict(repeat=r['repeat'],valid=r['valid'],reward=r.get('reward'),phase=r['phase']) for r in selected if r['task']==t] for t in TASKS})
        if arm!='native_stats':arms[arm]['costs']=helper.cost_comparison(costrows,arm,'native_stats')
    report=dict(at=now(),terminal=sum(r['phase']=='terminal' for r in rows),planned=24,arms=arms,records=rows,
        scope=read(MANIFEST)['scope'],separate_from_main_round90=True)
    write(ART/f'tb21_analysis_{TAG}.json',report);return report


def schedule():
    from scripts.validate_two_sampling_methods_round285 import server_info
    infos=[server_info(h) for h in HOSTS];write(DEST/'endpoints.json',infos);assert all(x['compatible'] for x in infos)
    children=[]
    for row in read(MANIFEST)['rows']:
        assert not Path(row['outcome']).parent.exists(),'Never repeat attempted repetitions'
        with (DEST/(row['name']+'.log')).open('ab') as log:
            p=subprocess.Popen([PYTHON,str(SOURCE/Path(__file__).name),'--trial',row['name']],cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
        children.append((row,p))
    while True:
        write(DEST/'queue.json',dict(at=now(),pid=__import__('os').getpid(),rows=[dict(r,pid=p.pid,exit_code=p.poll()) for r,p in children]));analyze()
        if all(p.poll() is not None for r,p in children):break
        time.sleep(25)
    write(DEST/'terminal.json',dict(at=now(),exit_codes=[p.returncode for r,p in children]))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--schedule',action='store_true');p.add_argument('--trial');args=p.parse_args()
    if args.prepare:prepare()
    elif args.schedule:schedule()
    elif args.trial:asyncio.run(trial(args.trial))
