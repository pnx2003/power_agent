"""Same experience potential with an original-policy independence proposal."""
import argparse
import asyncio
import json
from pathlib import Path
import shutil
import sys

ROOT=Path('/cpfs01/pnx/power_agent')
sys.path.insert(0,str(ROOT))
from scripts import tb21_grounded_repair_round73 as controller

TAG='round74_20261013'
SOURCE=ROOT/'artifacts'/('tb21_q0_repair_source_'+TAG)
MANIFEST=ROOT/'artifacts'/('tb21_q0_repair_manifest_'+TAG+'.json')
STATE=ROOT/'artifacts'/('tb21_q0_repair_queue_'+TAG+'.json')
REPORT=ROOT/'artifacts'/('tb21_q0_repair_analysis_'+TAG+'.json')
CONTROL_MANIFEST=ROOT/'artifacts/tb21_grounded_repair_manifest_round73_20261013.json'
ARM='bounded_repair_q0mh'


def prepare():
    if MANIFEST.exists():return json.loads(MANIFEST.read_text())
    previous=json.loads(CONTROL_MANIFEST.read_text())
    shutil.copytree(Path(previous['source_snapshot']),SOURCE,ignore=shutil.ignore_patterns('__pycache__'))
    for filename in ('bounded_repair_sampling_round72.py','grounded_repair_sampling_round73.py'):
        shutil.copyfile(ROOT/'power_agent'/filename,SOURCE/'power_agent'/filename)
    for filename in ('tb21_q0_repair_round74.py','tb21_grounded_repair_round73.py'):
        shutil.copyfile(ROOT/'scripts'/filename,SOURCE/'scripts'/filename)
    configs=ROOT/'artifacts'/('tb21_q0_repair_configs_'+TAG);configs.mkdir()
    trials=ROOT/'artifacts'/('tb21_q0_repair_trials_'+TAG)
    rows=[]
    for control in previous['rows']:
        if control['arm']!='bounded_repair_mh':continue
        name=control['name'].replace('bounded_repair_mh',ARM).replace('round73','round74').replace('_constructor_refill1','')
        config=json.loads(Path(control['configuration']).read_text())
        config.update(trial_name=name,trials_dir=str(trials))
        config['agent']['concurrency_group']=name
        config['agent']['kwargs'].update(experiment_arm=ARM,repair_index_path=str(SOURCE/'repair_memory.json'),
            experience_index_path=str(SOURCE/'compiled_training_experience.json'))
        path=configs/(name+'.json');controller.write(path,config)
        rows.append(dict(control,name=name,arm=ARM,configuration=str(path),outcome=str(trials/name/'outcome.json'),
            phase='registered',matched_qe_MH_outcome=control['outcome']))
    record=dict(previous,rows=rows,arms=[ARM],source_snapshot=str(SOURCE),control_manifest=str(CONTROL_MANIFEST),
        target='Same q0 stopping-prefix * exp(2B) as round73',proposal='Independent q0 at fixed native thought',
        log_accept='min(0, 2*(B(y)-B(x)))',extra_zero_output_scores=0,
        primary_comparisons=[ARM+' vs base',ARM+' vs bounded_noguide',ARM+' vs bounded_lesson',ARM+' vs bounded_repair_mh'])
    record.pop('constructor_refill_reason',None)
    controller.write(MANIFEST,record);return record


def analyze():
    manifest=json.loads(MANIFEST.read_text());controls=json.loads(CONTROL_MANIFEST.read_text())
    by={}
    for row in manifest['rows']+controls['rows']:
        if row['stage']!='screen12':continue
        path=Path(row['outcome']);d=json.loads(path.read_text())if path.exists()else{}
        if d.get('phase')=='terminal':by[row['task'],row['arm']]=d
        base=Path(row['base_outcome']);by[row['task'],'base']=json.loads(base.read_text())
    def valid(d):return d.get('raw_reward')in(0,1)and all(d.get(k)for k in('actual_resources_verified','output_charge_verified','cleanup_complete'))
    arms=('base','bounded_noguide','bounded_lesson','bounded_repair_mh',ARM)
    report=dict(arms={},paired={},method_exceeds_base_confirmed=False,development_screen_not_holdout=True)
    for arm in arms:
        records=[by[t,arm]for t in manifest['tasks']if(t,arm)in by]
        report['arms'][arm]=dict(completed=len(records),successes=sum(d.get('raw_reward')==1 for d in records),
            verified=sum(valid(d)for d in records),physical_output=sum(d.get('physical_RPC',{}).get('known_output_tokens',0)for d in records))
    for control in arms[:-1]:
        pairs=[(by[t,ARM],by[t,control])for t in manifest['tasks']if(t,ARM)in by and(t,control)in by]
        pairs=[(a,b)for a,b in pairs if valid(a)and valid(b)]
        report['paired'][ARM+'_vs_'+control]=dict(evaluable_pairs=len(pairs),
            wins=sum(a['raw_reward']>b['raw_reward']for a,b in pairs),losses=sum(a['raw_reward']<b['raw_reward']for a,b in pairs),
            method_successes=sum(a['raw_reward']==1 for a,b in pairs),control_successes=sum(b['raw_reward']==1 for a,b in pairs),
            incomplete=len(pairs)!=len(manifest['tasks']))
    controller.write(REPORT,report);return report


def configure():
    controller.TAG=TAG;controller.SOURCE=SOURCE;controller.MANIFEST=MANIFEST
    controller.STATE=STATE;controller.REPORT=REPORT;controller.ARMS=(ARM,)
    controller.WORKER_FILENAME=Path(__file__).name
    controller.analyze=analyze


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--prepare',action='store_true');parser.add_argument('--schedule',action='store_true');parser.add_argument('--trial');parser.add_argument('--analyze',action='store_true');args=parser.parse_args()
    if args.prepare:print(json.dumps(dict(registered=len(prepare()['rows']),launched=False)))
    else:
        configure()
        if args.schedule:controller.schedule()
        elif args.trial:asyncio.run(controller.trial(args.trial))
        elif args.analyze:print(json.dumps(analyze()))
