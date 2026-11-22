"""Identical fixed8 protocol, two prespecified new seeds, all36cells retained."""
from datetime import datetime,timezone
import json
from pathlib import Path
import random
import shutil

ROOT=Path('/cpfs01/pnx/power_agent')
OLD=ROOT/'artifacts/direct_action_actor_source_round48_20261012'
SOURCE=ROOT/'artifacts/direct_action_actor_source_round49_20261012'
CONFIGS=ROOT/'artifacts/direct_action_configs_round49_20261012'
TRIALS=ROOT/'artifacts/direct_action_trials_round49_20261012'


def main():
    if SOURCE.exists()or CONFIGS.exists():raise RuntimeError('Preserve confirmation once registered')
    queue=json.loads((ROOT/'artifacts/direct_action_owned_queue_round48_20261012.json').read_text())
    assert queue['phase']=='terminal_fixed18'
    old=json.loads((OLD/'driver-manifest.json').read_text())
    shutil.copytree(OLD,SOURCE,ignore=shutil.ignore_patterns('__pycache__','*.log'))
    for name in ['scripts/run_direct_action_trial_round49.py','scripts/queue_direct_action_round49.py']:
        shutil.copyfile(ROOT/name,SOURCE/name)
    CONFIGS.mkdir();rows=[]
    for seed in [2026104811,2026104812]:
        for item in old['trials']:
            config=json.loads(Path(item['configuration']).read_text())
            name=item['name'].replace('seed2026104801',f'seed{seed}').replace('round48','round49')
            config.update(trial_name=name,trials_dir=str(TRIALS))
            config['agent']['kwargs'].update(sampling_seed=seed,experience_index_path=str(SOURCE/'data/compiled_experiences.json'))
            path=CONFIGS/(name+'.json');path.write_text(json.dumps(config,indent=2)+'\n')
            rows.append(dict(item,name=name,seed=seed,configuration=str(path),execution_source_snapshot=str(SOURCE),
                public_task_input_snapshot=str(SOURCE/'task_public_inputs'/item['task']),driver_module='scripts.run_direct_action_trial_round49'))
    qualification=next(r for r in rows if r['arm']=='feedback'and r['task']=='task_000007_eadb8636'and r['seed']==2026104811)
    rows.remove(qualification);random.Random(2026104900).shuffle(rows);rows=[qualification]+rows
    registration=ROOT/'artifacts/direct_action_registration_round49_20261012.json';at=datetime.now(timezone.utc).isoformat()
    registration.write_text(json.dumps(dict(at=at,phase='registered_before_any_confirmation_actor',fixed_cells=36,
        confirmation_seeds=[2026104811,2026104812],all_original_eight_tasks_retained=True,
        original_R48_protocol=str(ROOT/'artifacts/direct_action_registration_round48_20261012.json'),
        actor_and_checker_source_byte_identical_to_R48=True,no_parameter_metric_task_or_arm_tuning=True,
        primary='All16paired official full-task rewards across the original8 tasks and2freshseeds; DIRECTpackage vs originalTHINK.',
        secondary='All4eligible public-oracle paired DIRECTvisible vs DIRECTwithheld.',
        all36outcomes_and_unknowns_retained=True,output_cap=8192,actor_seconds=510,publication_reserve_seconds=90,
        official_verifier_seconds=600,source_audit_unchanged=True,physical_usage_and_cleanup_checks_unchanged=True,
        seed_intent_before_pilot_finish=str(ROOT/'artifacts/direct_action_confirmation_intent_before_pilot_finish_20261012.json'),
        randomized_remaining_order_seed=2026104900,qualification_reward_not_a_gate=True,
        no_89task_generalization_or_novelty_claim=True,Fable_calls=0,
        rows=[{k:r[k]for k in ['name','task','arm','seed','endpoint']}for r in rows]),indent=2)+'\n')
    manifest=dict(old,at=at,source_snapshot=str(SOURCE),frozen_guide=str(SOURCE/'data/compiled_experiences.json'),
        registration=str(registration),trials=rows)
    (SOURCE/'driver-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(dict(source=str(SOURCE),fixed_cells=36,actors_launched=False)))


if __name__=='__main__':main()
