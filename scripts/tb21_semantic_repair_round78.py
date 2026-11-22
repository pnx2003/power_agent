"""Fixed-task semantic MH and same verified-experience lesson control."""
import argparse
import asyncio
import json
from pathlib import Path
import shutil
import sys

ROOT=Path('/cpfs01/pnx/power_agent');sys.path.insert(0,str(ROOT))
from scripts import tb21_grounded_repair_round73 as controller

TAG='round78_20261013'
SOURCE=ROOT/'artifacts'/('tb21_semantic_repair_source_'+TAG)
MANIFEST=ROOT/'artifacts'/('tb21_semantic_repair_manifest_'+TAG+'.json')
STATE=ROOT/'artifacts'/('tb21_semantic_repair_queue_'+TAG+'.json')
REPORT=ROOT/'artifacts'/('tb21_semantic_repair_analysis_'+TAG+'.json')
REFERENCE=ROOT/'artifacts/tb21_grounded_repair_manifest_round73_20261013.json'
ARMS=('semantic_repair_q0mh','verified_recovery_lesson')


def prepare():
    if MANIFEST.exists():return json.loads(MANIFEST.read_text())
    previous=json.loads(REFERENCE.read_text());prior=Path(previous['source_snapshot'])
    shutil.copytree(prior,SOURCE,ignore=shutil.ignore_patterns('__pycache__'))
    for file in('bounded_repair_sampling_round72.py','semantic_repair_sampling_round77.py'):
        shutil.copyfile(ROOT/'power_agent'/file,SOURCE/'power_agent'/file)
    for file in('tb21_semantic_repair_round78.py','tb21_grounded_repair_round73.py'):
        shutil.copyfile(ROOT/'scripts'/file,SOURCE/'scripts'/file)
    driver=SOURCE/'scripts/tb21_two_machine_round68.py'
    driver.write_text(driver.read_text().replace('from power_agent.grounded_repair_sampling_round73 import GroundedRepairTB21Agent as TB21LocalSamplingAgent',
        'from power_agent.semantic_repair_sampling_round77 import SemanticRepairTB21Agent as TB21LocalSamplingAgent'))
    shutil.copyfile(ROOT/'artifacts/verified_public_recovery_memory_round77_20261013.json',SOURCE/'repair_memory.json')
    configs=ROOT/'artifacts'/('tb21_semantic_repair_configs_'+TAG);configs.mkdir()
    trials=ROOT/'artifacts'/('tb21_semantic_repair_trials_'+TAG);rows=[]
    for control in previous['rows']:
        if control['arm']!='bounded_repair_mh':continue
        arms=ARMS if control['stage']=='screen12'else ARMS[:1]
        for arm in arms:
            name=control['name'].replace('bounded_repair_mh',arm).replace('round73','round78').replace('_constructor_refill1','')
            config=json.loads(Path(control['configuration']).read_text())
            config.update(trial_name=name,trials_dir=str(trials));config['agent'].update(name='tb21-semantic-repair-round78',
                import_path='power_agent.semantic_repair_sampling_round77:SemanticRepairTB21Agent',concurrency_group=name)
            config['agent']['kwargs'].update(experiment_arm=arm,repair_index_path=str(SOURCE/'repair_memory.json'),
                experience_index_path=str(SOURCE/'compiled_training_experience.json'))
            path=configs/(name+'.json');controller.write(path,config)
            rows.append(dict(control,name=name,arm=arm,configuration=str(path),outcome=str(trials/name/'outcome.json'),phase='registered'))
    record=dict(previous,rows=rows,arms=list(ARMS),source_snapshot=str(SOURCE),
        source='290 public-rerun-confirmed transitions from 133 independent successful training tasks.',
        potential='Frozen student binary semantic compatibility, conditional on YES/NO; uncalibrated.',
        proposal='Independent q0 at fixed native thought',target='q0(stopping-prefix)*exp(2B)',
        log_accept='min(0,2*(B(y)-B(x)))',extra_zero_output_scores_per_MH_event=2,
        classifier_inputs_and_wall_time_counted=True,external_online_teacher_calls=0,
        control_manifest=str(REFERENCE),same_verified_examples_available_to_lesson_control=True,
        primary_comparisons=['semantic_repair_q0mh vs base','semantic_repair_q0mh vs bounded_noguide',
            'semantic_repair_q0mh vs bounded_repair_q0mh','semantic_repair_q0mh vs verified_recovery_lesson'],
        native_scoring_gate_requires_five_public_error_classes=True)
    record.pop('constructor_refill_reason',None);controller.write(MANIFEST,record);return record


def analyze():
    current=json.loads(MANIFEST.read_text())
    manifests=[current,json.loads(REFERENCE.read_text()),json.loads((ROOT/'artifacts/tb21_q0_repair_manifest_round74_20261013.json').read_text())]
    by={};qual=[]
    for manifest in manifests:
        for row in manifest['rows']:
            p=Path(row['outcome']);d=json.loads(p.read_text())if p.exists()else{}
            if row['stage']=='screen12':
                if d.get('phase')=='terminal':by[row['task'],row['arm']]=d
                by[row['task'],'base']=json.loads(Path(row['base_outcome']).read_text())
            elif manifest is current and d.get('phase')=='terminal':qual.append(d)
    def valid(d):return d.get('raw_reward')in(0,1)and all(d.get(k)for k in('actual_resources_verified','output_charge_verified','cleanup_complete'))
    report=dict(arms={},paired={},qualifications=qual,method_exceeds_base_confirmed=False,
        development_screen_not_holdout=True,Fable_calls=0)
    arms=('base','bounded_noguide','bounded_lesson','bounded_repair_mh','bounded_repair_q0mh')+ARMS
    for arm in arms:
        records=[by[t,arm]for t in current['tasks']if(t,arm)in by]
        prefix_records=[x for d in records for x in (d.get('actor_metadata')or{}).get('metadata',{}).get('tb21_round61',{}).get('local_prefix_records',[])]
        report['arms'][arm]=dict(completed=len(records),successes=sum(d.get('raw_reward')==1 for d in records),
            verified=sum(valid(d)for d in records),physical_output=sum(d.get('physical_RPC',{}).get('known_output_tokens',0)for d in records),
            MH_updates=len(prefix_records),nonzero_potential_differences=sum(x.get('primary_B')!=x.get('proposal_B')for x in prefix_records))
    for arm in ARMS:
        for control in('base','bounded_noguide','bounded_repair_q0mh','verified_recovery_lesson'):
            if arm==control:continue
            pairs=[(by[t,arm],by[t,control])for t in current['tasks']if(t,arm)in by and(t,control)in by]
            pairs=[(a,b)for a,b in pairs if valid(a)and valid(b)]
            report['paired'][arm+'_vs_'+control]=dict(evaluable_pairs=len(pairs),
                wins=sum(a['raw_reward']>b['raw_reward']for a,b in pairs),losses=sum(a['raw_reward']<b['raw_reward']for a,b in pairs),
                method_successes=sum(a['raw_reward']==1 for a,b in pairs),control_successes=sum(b['raw_reward']==1 for a,b in pairs),
                incomplete=len(pairs)!=len(current['tasks']))
    controller.write(REPORT,report);return report


def configure():
    controller.TAG=TAG;controller.SOURCE=SOURCE;controller.MANIFEST=MANIFEST
    controller.STATE=STATE;controller.REPORT=REPORT;controller.ARMS=ARMS
    controller.WORKER_FILENAME=Path(__file__).name;controller.analyze=analyze
    controller.ADDITIONAL_NATIVE_PREFIX='semantic_repair_native'


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--prepare',action='store_true');parser.add_argument('--schedule',action='store_true');parser.add_argument('--trial');parser.add_argument('--analyze',action='store_true');args=parser.parse_args()
    if args.prepare:print(json.dumps(dict(registered=len(prepare()['rows']),launched=False)))
    else:
        configure()
        if args.schedule:controller.schedule()
        elif args.trial:asyncio.run(controller.trial(args.trial))
        elif args.analyze:print(json.dumps(analyze()))
