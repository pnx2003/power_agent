"""Identical fixed8 teacher protocol, two prespecified new seeds, all64cells retained."""
from datetime import datetime,timezone
import json
from pathlib import Path
import random
import shutil

ROOT=Path('/cpfs01/pnx/power_agent')
OLD=ROOT/'artifacts/opus_coach_actor_source_round51_20261013'
SOURCE=ROOT/'artifacts/opus_coach_actor_source_round53_20261013'
CONFIGS=ROOT/'artifacts/opus_coach_configs_round53_20261013'
TRIALS=ROOT/'artifacts/opus_coach_trials_round53_20261013'


def main():
    if SOURCE.exists()or CONFIGS.exists():raise RuntimeError('Preserve confirmation once registered')
    queue=json.loads((ROOT/'artifacts/opus_coach_owned_queue_round51_20261013.json').read_text())
    assert queue['phase']=='terminal_fixed32'
    old=json.loads((OLD/'driver-manifest.json').read_text())
    shutil.copytree(OLD,SOURCE,ignore=shutil.ignore_patterns('__pycache__','*.log'))
    for name in ['scripts/run_opus_coach_trial_round53.py','scripts/queue_opus_coach_round53.py']:
        shutil.copyfile(ROOT/name,SOURCE/name)
    actor_files=[p for folder in ['power_agent','research'] for p in (OLD/folder).rglob('*.py')]
    readback=dict(at=datetime.now(timezone.utc).isoformat(),actor_files_compared=len(actor_files),
        all_actor_bytes_identical=all(p.read_bytes()==(SOURCE/p.relative_to(OLD)).read_bytes()for p in actor_files),
        frozen_guide_bytes_identical=(OLD/'data/compiled_experiences.json').read_bytes()==(SOURCE/'data/compiled_experiences.json').read_bytes(),
        comparison_method='read_bytes equality; complete actor files including Opus coach')
    assert readback['all_actor_bytes_identical']and readback['frozen_guide_bytes_identical']
    (ROOT/'artifacts/opus_coach_confirmation_source_readback_round53_20261013.json').write_text(json.dumps(readback,indent=2)+'\n')
    CONFIGS.mkdir();rows=[]
    for seed in [2026105111,2026105112]:
        for item in old['trials']:
            config=json.loads(Path(item['configuration']).read_text())
            name=item['name'].replace('seed2026105101',f'seed{seed}').replace('round51','round53')
            config.update(trial_name=name,trials_dir=str(TRIALS))
            config['agent']['kwargs'].update(sampling_seed=seed,experience_index_path=str(SOURCE/'data/compiled_experiences.json'))
            path=CONFIGS/(name+'.json');path.write_text(json.dumps(config,indent=2)+'\n')
            rows.append(dict(item,name=name,seed=seed,configuration=str(path),execution_source_snapshot=str(SOURCE),
                public_task_input_snapshot=str(SOURCE/'task_public_inputs'/item['task']),driver_module='scripts.run_opus_coach_trial_round53'))
    qualification=next(r for r in rows if r['arm']=='feedback'and r['task']=='task_000006_74a36316'and r['seed']==2026105111)
    rows.remove(qualification);random.Random(2026105300).shuffle(rows);rows=[qualification]+rows
    registration=ROOT/'artifacts/opus_coach_registration_round53_20261013.json';at=datetime.now(timezone.utc).isoformat()
    registration.write_text(json.dumps(dict(teacher='claude-opus-5-5',stronger_teacher_capacity_disclosed=True,all_models_share8192=True,teacher_cap768=True,at=at,phase='registered_before_any_confirmation_actor',fixed_cells=64,
        confirmation_seeds=[2026105111,2026105112],all_original_eight_tasks_retained=True,
        original_R51_protocol=str(ROOT/'artifacts/opus_coach_registration_round51_20261013.json'),
        actor_and_checker_source_byte_identical_to_R51=True,no_parameter_metric_task_or_arm_tuning=True,
        primary='All16paired official full-task rewards across the original8 tasks and2freshseeds; DIRECTplusOpus vs originalTHINK.',
        secondary='All16paired visibleOpus vs paidwithheldOpus, plus uncoachedDIRECT contextual controls.',
        all64outcomes_and_unknowns_retained=True,output_cap=8192,actor_seconds=510,publication_reserve_seconds=90,
        official_verifier_seconds=600,source_audit_unchanged=True,physical_usage_and_cleanup_checks_unchanged=True,
        seed_intent_before_pilot_finish=str(ROOT/'artifacts/opus_coach_confirmation_intent_before_pilot_finish_round53_20261013.json'),
        randomized_remaining_order_seed=2026105300,qualification_reward_not_a_gate=True,
        no_89task_generalization_or_novelty_claim=True,Fable_calls=0,
        rows=[{k:r[k]for k in ['name','task','arm','seed','endpoint']}for r in rows]),indent=2)+'\n')
    manifest=dict(old,at=at,source_snapshot=str(SOURCE),frozen_guide=str(SOURCE/'data/compiled_experiences.json'),
        registration=str(registration),trials=rows)
    (SOURCE/'driver-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(dict(source=str(SOURCE),fixed_cells=64,actors_launched=False)))


if __name__=='__main__':main()
