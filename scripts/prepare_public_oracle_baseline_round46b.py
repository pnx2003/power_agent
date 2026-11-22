"""Prospective original-policy baselines for the complete revised package."""
from datetime import datetime,timezone
import json
from pathlib import Path
import shutil

ROOT=Path('/cpfs01/pnx/power_agent')
OLD=ROOT/'artifacts/public_oracle_actor_source_round46_20261012'
SOURCE=ROOT/'artifacts/public_oracle_actor_source_round46b_20261012'
CONFIGS=ROOT/'artifacts/public_oracle_configs_round46b_20261012'
TRIALS=ROOT/'artifacts/public_oracle_trials_round46b_20261012'


def main():
    if SOURCE.exists()or CONFIGS.exists():raise RuntimeError('Preserve supplemental registration')
    old=json.loads((OLD/'driver-manifest.json').read_text())
    shutil.copytree(OLD,SOURCE,ignore=shutil.ignore_patterns('__pycache__','*.log'))
    shutil.copyfile(ROOT/'scripts/run_public_oracle_trial_round46b.py',SOURCE/'scripts/run_public_oracle_trial_round46b.py')
    CONFIGS.mkdir();rows=[]
    for item in old['trials']:
        if item['arm']!='feedback':continue
        config=json.loads(Path(item['configuration']).read_text())
        name=item['name'].replace('feedback','baseline').replace('round46','round46b')
        config.update(trial_name=name,trials_dir=str(TRIALS))
        config['agent']['kwargs'].update(cegis_arm='baseline',public_oracle=None,early_candidate_protocol=False,
            experience_index_path=str(SOURCE/'data/compiled_experiences.json'))
        path=CONFIGS/(name+'.json');path.write_text(json.dumps(config,indent=2)+'\n')
        row=dict(item,name=name,arm='baseline',configuration=str(path),
            public_task_input_snapshot=str(SOURCE/'task_public_inputs'/item['task']),
            execution_source_snapshot=str(SOURCE),driver_module='scripts.run_public_oracle_trial_round46b',
            compared_feedback=item['name'])
        rows.append(row)
    at=datetime.now(timezone.utc).isoformat()
    registration=ROOT/'artifacts/public_oracle_registration_round46b_20261012.json'
    registration.write_text(json.dumps(dict(at=at,fixed_cells=6,phase='registered_before_supplemental_baseline_actors',
        paired_main_seeds=[2026104601,2026104602,2026104603],same_endpoint_within_pair=True,
        treatment='Entire R46 package: shared early-candidate protocol, factual budget/candidate receipts and bounded oracle feedback.',
        baseline='Original native frozen-guide policy, no oracle checker, no shared early-candidate protocol or receipts.',
        budgets_and_official_full_task_verifier_unchanged=True,
        pure_feedback_effect='Separate original R46 feedback/withheld comparison holds early protocol and receipts common.',
        outcome_not_a_selection_criterion=True,all_six_fixed_pairs_preserved=True,
        no_benchmark_answer_constants_added=True,Fable_calls=0,
        rows=[{k:r[k]for k in ['name','task','seed','endpoint','compared_feedback']}for r in rows]),indent=2)+'\n')
    manifest=dict(old,at=at,source_snapshot=str(SOURCE),frozen_guide=str(SOURCE/'data/compiled_experiences.json'),
        registration=str(registration),trials=rows)
    (SOURCE/'driver-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(dict(source=str(SOURCE),fixed_baselines=len(rows),actors_launched=False)))


if __name__=='__main__':main()
