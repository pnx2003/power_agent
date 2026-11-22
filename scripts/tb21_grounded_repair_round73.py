"""Fixed twelve-task, three-arm continuation of the two-machine screen."""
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
TAG='round73_20261013'
SOURCE=ROOT/'artifacts'/('tb21_grounded_repair_source_'+TAG)
MANIFEST=ROOT/'artifacts'/('tb21_grounded_repair_manifest_'+TAG+'.json')
STATE=ROOT/'artifacts'/('tb21_grounded_repair_queue_'+TAG+'.json')
REPORT=ROOT/'artifacts'/('tb21_grounded_repair_analysis_'+TAG+'.json')
PYTHON='/cpfs01/pnx/miniconda3/envs/tb2.1/bin/python'
WORKER_FILENAME=Path(__file__).name
ADDITIONAL_NATIVE_PREFIX=None
ARMS=('bounded_noguide','bounded_lesson','bounded_repair_mh')


def write(path,data):
    temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n');temporary.replace(path)


def prepare():
    if MANIFEST.exists():return json.loads(MANIFEST.read_text())
    previous=json.loads((ROOT/'artifacts/tb21_two_machine_manifest_round68_20261013.json').read_text())
    SOURCE.mkdir()
    shutil.copytree(ROOT/'power_agent',SOURCE/'power_agent',ignore=shutil.ignore_patterns('__pycache__'))
    (SOURCE/'scripts').mkdir()
    for filename in ('tb21_grounded_repair_round73.py','tb21_two_machine_round68.py',
                     'tb21_registry_recovery_round63.py','shared_endpoint_actor_reservations.py'):
        shutil.copyfile(ROOT/'scripts'/filename,SOURCE/'scripts'/filename)
    driver=SOURCE/'scripts/tb21_two_machine_round68.py'
    driver.write_text(driver.read_text().replace(
        'from power_agent.tb21_completion_aware_round68 import CompletionAwareTB21Agent as TB21LocalSamplingAgent',
        'from power_agent.grounded_repair_sampling_round73 import GroundedRepairTB21Agent as TB21LocalSamplingAgent'))
    shutil.copyfile(ROOT/'artifacts/grounded_full_recovery_memory_round73_20261013.json',SOURCE/'repair_memory.json')
    shutil.copyfile(Path(previous['source_snapshot'])/'compiled_training_experience.json',SOURCE/'compiled_training_experience.json')
    configs=ROOT/'artifacts'/('tb21_grounded_repair_configs_'+TAG);configs.mkdir()
    trials=ROOT/'artifacts'/('tb21_grounded_repair_trials_'+TAG)
    bases=[r for r in previous['rows']if r['stage']=='screen12'and r['arm']=='base']
    specifications=[(r,arm,'screen12')for r in bases for arm in ARMS]
    qualifiers=[r for r in previous['rows']if r['stage']=='qualification'and r['arm']=='base']
    specifications=[(r,'bounded_repair_mh','qualification')for r in qualifiers]+specifications
    rows=[]
    for control,arm,stage in specifications:
        config=json.loads(Path(control['configuration']).read_text())
        name=control['name'].replace('tb21-base-','tb21-'+arm+'-').replace('round68','round73').replace('round65','round73')
        config.update(trial_name=name,trials_dir=str(trials))
        config['agent'].update(name='tb21-grounded-repair-round73',
            import_path='power_agent.grounded_repair_sampling_round73:GroundedRepairTB21Agent',concurrency_group=name)
        config['agent']['kwargs'].update(experiment_arm=arm,repair_index_path=str(SOURCE/'repair_memory.json'),
            experience_index_path=str(SOURCE/'compiled_training_experience.json'))
        path=configs/(name+'.json');write(path,config)
        public=SOURCE/'task_public_inputs'/control['task']
        if not public.exists():
            shutil.copytree(Path(previous['source_snapshot'])/'task_public_inputs'/control['task'],public)
        rows.append(dict(name=name,task=control['task'],arm=arm,stage=stage,seed=control['seed'],
            endpoint=control['endpoint'],pool='validation',configuration=str(path),
            outcome=str(trials/name/'outcome.json'),base_outcome=control['outcome'],phase='registered'))
    manifest=dict(tasks=previous['tasks'],arms=list(ARMS),rows=rows,source_snapshot=str(SOURCE),
        matched_base_manifest=str(ROOT/'artifacts/tb21_two_machine_manifest_round68_20261013.json'),
        seed_endpoint_task_resources_equal_to_base=True,output_cap_all_physical_generation=16384,
        bounded_thought_cap=256,MH_width=128,max_MH_events=2,potential_weight=2.,
        source='Full independent author-success training trajectories, 42 entity-attached edit transitions.',
        no_current_task_grade_online=True,task_instruction_overlap_excluded=True,
        fixed_before_new_grades=True,development_screen_not_holdout=True,Fable_calls=0,
        primary_comparisons=['bounded_repair_mh vs base','bounded_repair_mh vs bounded_noguide',
                             'bounded_repair_mh vs bounded_lesson'],
        controls='Same short thought; ordinary q0 vs temporary recovery guide qe vs one q0-anchored MH update.',
        full_pool_4_validation_pool_4_per_endpoint=True)
    write(MANIFEST,manifest);return manifest


async def trial(name):
    global SOURCE
    SOURCE=Path(json.loads(MANIFEST.read_text())['source_snapshot'])
    sys.path[:0]=[str(SOURCE),str(ROOT),'/cpfs01/pnx/terminal-bench-2-1']
    from scripts import tb21_two_machine_round68 as driver
    driver.SOURCE=SOURCE;driver.MANIFEST=MANIFEST
    await driver.trial(name)


def analyze():
    manifest=json.loads(MANIFEST.read_text());by={};qualifications=[]
    for row in manifest['rows']:
        p=Path(row['outcome'])
        outcome=json.loads(p.read_text())if p.exists()else{}
        if outcome.get('phase')!='terminal':continue
        if row['stage']=='qualification':qualifications.append(outcome);continue
        by[row['task'],row['arm']]=outcome
        by[row['task'],'base']=json.loads(Path(row['base_outcome']).read_text())
    def valid(d):
        return d.get('raw_reward')in(0,1)and all(d.get(k)for k in('actual_resources_verified','output_charge_verified','cleanup_complete'))
    report=dict(arms={},comparisons={},qualifications=qualifications,method_exceeds_base_confirmed=False,
        development_screen_not_holdout=True,Fable_calls=0)
    for arm in ('base',)+ARMS:
        records=[by[t,arm]for t in manifest['tasks']if(t,arm)in by]
        report['arms'][arm]=dict(completed=len(records),successes=sum(r.get('raw_reward')==1 for r in records),
            unknown=sum(r.get('raw_reward')is None for r in records),valid=sum(valid(r)for r in records),
            physical_output=sum(r.get('physical_RPC',{}).get('known_output_tokens',0)for r in records),
            MH_updates=sum(len((r.get('actor_metadata')or{}).get('metadata',{}).get('tb21_round61',{}).get('local_prefix_records',[]))for r in records))
    for arm in ARMS:
        for control in ('base','bounded_noguide','bounded_lesson'):
            if arm==control:continue
            pairs=[(by[t,arm],by[t,control])for t in manifest['tasks']if(t,arm)in by and(t,control)in by]
            usable=[(a,b)for a,b in pairs if valid(a)and valid(b)]
            report['comparisons'][arm+'_vs_'+control]=dict(completed_pairs=len(pairs),evaluable_pairs=len(usable),
                wins=sum(a['raw_reward']>b['raw_reward']for a,b in usable),
                losses=sum(a['raw_reward']<b['raw_reward']for a,b in usable),
                method_successes=sum(a['raw_reward']==1 for a,b in usable),control_successes=sum(b['raw_reward']==1 for a,b in usable),
                incomplete=len(usable)<len(manifest['tasks']))
    write(REPORT,report);return report


def schedule(resume=False):
    global SOURCE
    if STATE.exists()and not resume:raise RuntimeError('Preserve existing coordinator')
    manifest=json.loads(MANIFEST.read_text());rows=manifest['rows'];children=[]
    SOURCE=Path(manifest['source_snapshot'])
    if resume and STATE.exists():
        from scripts.shared_endpoint_actor_reservations import process_live
        previous=json.loads(STATE.read_text())
        if process_live(previous['pid']):raise RuntimeError('Original coordinator is still live')
        saved={r['name']:r for r in previous['rows']}
        class AdoptedProcess:
            returncode=None
            def __init__(self,pid):self.pid=pid
            def poll(self):return None if process_live(self.pid)else 0
        for row in rows:
            old=saved.get(row['name'])
            if old:
                for key in('phase','pid','log','exit_code'):
                    if key in old:row[key]=old[key]
                if row['phase']=='driver_started':
                    row['adopted_existing_driver']=True
                    row['adopted_process_exit_code_unknown']=True
                    children.append((AdoptedProcess(row['pid']),row))
    state=dict(pid=os.getpid(),phase='waiting_native_proofs',rows=rows)
    while True:
        proofs=[json.loads((ROOT/'artifacts'/f'grounded_repair_native_{host}_{TAG}.json').read_text())
                for host in ('local','remote145')]
        if any(p.get('phase')=='terminal'and not p.get('passed')for p in proofs):
            state['phase']='native_proof_failed';write(STATE,state);return
        native_ready={p['endpoint']for p in proofs if p.get('passed')}
        if ADDITIONAL_NATIVE_PREFIX:
            additional=[json.loads((ROOT/'artifacts'/f'{ADDITIONAL_NATIVE_PREFIX}_{host}_round77_20261013.json').read_text())
                        for host in('local','remote145')]
            if any(p.get('phase')=='terminal'and not p.get('passed')for p in additional):
                state['phase']='semantic_mechanism_proof_failed';write(STATE,state);return
            native_ready.intersection_update(p['endpoint']for p in additional if p.get('passed'))
        for process,row in children:
            if process.poll()is not None:row.update(phase='driver_terminal',exit_code=process.returncode)
        qualifiers=[r for r in rows if r['stage']=='qualification']
        finished_qualifiers=[r for r in qualifiers if r['phase']=='driver_terminal']
        if finished_qualifiers:
            proof=[json.loads(Path(r['outcome']).read_text())for r in finished_qualifiers]
            if not all(all(p.get(k)for k in('actual_resources_verified','output_charge_verified','cleanup_complete'))for p in proof):
                state['phase']='qualification_infrastructure_failure';write(STATE,state);analyze();return
        screen_ready={r['endpoint']for r in finished_qualifiers}
        state['phase']='screen12_running'if screen_ready else'qualification_running'
        state['native_ready_endpoints']=sorted(native_ready)
        state['screen_ready_endpoints']=sorted(screen_ready)
        active=Counter(r['endpoint']for p,r in children if p.poll()is None)
        for row in rows:
            if(row['phase']!='registered'or active[row['endpoint']]>=4
               or row['endpoint']not in native_ready
               or(row['endpoint']not in screen_ready and row['stage']!='qualification')):continue
            log=ROOT/'logs'/(row['name']+'.log')
            with log.open('x')as stream:
                process=subprocess.Popen([PYTHON,str(SOURCE/'scripts'/WORKER_FILENAME),'--trial',row['name']],
                    cwd=SOURCE,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
            row.update(phase='driver_started',pid=process.pid,log=str(log));children.append((process,row));active[row['endpoint']]+=1
        write(STATE,state);analyze()
        if all(r['phase']=='driver_terminal'for r in rows):
            state['phase']='terminal_fixed12_three_arms';write(STATE,state);return
        time.sleep(15)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--prepare',action='store_true');parser.add_argument('--schedule',action='store_true');parser.add_argument('--analyze',action='store_true');parser.add_argument('--trial');args=parser.parse_args()
    if args.prepare:print(json.dumps(dict(registered=len(prepare()['rows']),launched=False)))
    elif args.schedule:schedule()
    elif args.analyze:print(json.dumps(analyze()))
    elif args.trial:asyncio.run(trial(args.trial))
