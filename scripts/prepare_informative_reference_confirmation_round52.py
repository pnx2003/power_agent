"""Identical fixed8 protocol, two prespecified new seeds, all18cells retained."""
from datetime import datetime,timezone
import json
from pathlib import Path
import random
import shutil

ROOT=Path('/cpfs01/pnx/power_agent')
OLD=ROOT/'artifacts/informative_reference_actor_source_round50_20261013'
SOURCE=ROOT/'artifacts/informative_reference_actor_source_round52_20261013'
CONFIGS=ROOT/'artifacts/informative_reference_configs_round52_20261013'
TRIALS=ROOT/'artifacts/informative_reference_trials_round52_20261013'


def main():
    if SOURCE.exists()or CONFIGS.exists():raise RuntimeError('Preserve confirmation once registered')
    queue=json.loads((ROOT/'artifacts/informative_reference_owned_queue_round50_20261013.json').read_text())
    assert queue['phase']=='terminal_fixed18'
    old=json.loads((OLD/'driver-manifest.json').read_text())
    shutil.copytree(OLD,SOURCE,ignore=shutil.ignore_patterns('__pycache__','*.log'))
    for name in ['scripts/run_informative_reference_trial_round52.py','scripts/queue_informative_reference_round52.py']:
        shutil.copyfile(ROOT/name,SOURCE/name)
    paths=[p for folder in ['power_agent','research']for p in (OLD/folder).rglob('*.py')]
    readback=dict(actor_files=len(paths),all_actor_bytes_identical=all(p.read_bytes()==(SOURCE/p.relative_to(OLD)).read_bytes()for p in paths),guide_bytes_identical=(OLD/'data/compiled_experiences.json').read_bytes()==(SOURCE/'data/compiled_experiences.json').read_bytes())
    assert readback['all_actor_bytes_identical']and readback['guide_bytes_identical']
    (ROOT/'artifacts/informative_reference_confirmation_source_readback_round52_20261013.json').write_text(json.dumps(readback,indent=2)+'\n')
    CONFIGS.mkdir();rows=[]
    originals={r['task']:{a:next(x for x in old['trials']if x['task']==r['task']and x['arm']==a)for a in ['feedback','baseline','withheld']}for r in old['trials']}
    templates=[item for arms in originals.values()for item in arms.values()]
    for seed in [2026105011,2026105012,2026105013]:
        for item in templates:
            config=json.loads(Path(item['configuration']).read_text())
            name=f'informative-reference-{item["arm"]}-{item["task"]}-seed{seed}-round52-20261013'
            config.update(trial_name=name,trials_dir=str(TRIALS))
            config['agent']['kwargs'].update(sampling_seed=seed,experience_index_path=str(SOURCE/'data/compiled_experiences.json'))
            path=CONFIGS/(name+'.json');path.write_text(json.dumps(config,indent=2)+'\n')
            rows.append(dict(item,name=name,seed=seed,configuration=str(path),execution_source_snapshot=str(SOURCE),
                public_task_input_snapshot=str(SOURCE/'task_public_inputs'/item['task']),driver_module='scripts.run_informative_reference_trial_round52'))
    qualification=next(r for r in rows if r['arm']=='feedback'and r['task']=='task_000007_eadb8636'and r['seed']==2026105011)
    rows.remove(qualification);random.Random(2026105200).shuffle(rows);rows=[qualification]+rows
    registration=ROOT/'artifacts/informative_reference_registration_round52_20261013.json';at=datetime.now(timezone.utc).isoformat()
    registration.write_text(json.dumps(dict(at=at,phase='registered_before_any_confirmation_actor',fixed_cells=18,
        confirmation_seeds=[2026105011,2026105012,2026105013],both_original_eligible_tasks_retained=True,
        original_R50_protocol=str(ROOT/'artifacts/informative_reference_registration_round50_20261013.json'),
        actor_and_checker_source_byte_identical_to_R50=True,no_parameter_metric_task_or_arm_tuning=True,
        primary='All6paired official full-task rewards across the original2eligible tasks and3freshseeds: minimal vs original projection, bothDIRECT.',
        secondary='All6eligible paired minimal-visible vs measurement-withheld, bothDIRECT.',
        all18outcomes_and_unknowns_retained=True,output_cap=8192,actor_seconds=510,publication_reserve_seconds=90,
        official_verifier_seconds=600,source_audit_unchanged=True,physical_usage_and_cleanup_checks_unchanged=True,
        no_acceptance_or_general8task_claim=True,confirmation_seed_selection='Fixed new seeds after complete R50 screen, before any R52 actor, no tuning.',
        randomized_remaining_order_seed=2026105200,qualification_reward_not_a_gate=True,
        no_89task_generalization_or_novelty_claim=True,Fable_calls=0,
        rows=[{k:r[k]for k in ['name','task','arm','seed','endpoint']}for r in rows]),indent=2)+'\n')
    manifest=dict(old,at=at,source_snapshot=str(SOURCE),frozen_guide=str(SOURCE/'data/compiled_experiences.json'),
        registration=str(registration),trials=rows)
    (SOURCE/'driver-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(dict(source=str(SOURCE),fixed_cells=18,actors_launched=False)))


if __name__=='__main__':main()
