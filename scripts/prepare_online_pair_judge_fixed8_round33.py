"""Prepare only: independent per-task acceptance stream, same original eight."""
import copy
from datetime import datetime,timezone
import difflib
import json
import math
from pathlib import Path
import random
import shutil
from harbor.models.trial.config import TrialConfig
from scripts.prepare_shared_prefix_late_preaction_fixed8_round31 import differences

ROOT=Path('/cpfs01/pnx/power_agent')
PREVIOUS=ROOT/'artifacts/online_pair_judge_late_preaction_source_round32_20261012'
SOURCE=ROOT/'artifacts/online_pair_judge_late_preaction_source_round33_20261012'
CONFIGS=ROOT/'artifacts/online_pair_judge_late_preaction_configs_round33_20261012'
TRIALS=ROOT/'artifacts/online_pair_judge_late_preaction_trials_round33_20261012'


def main():
    if SOURCE.exists()or CONFIGS.exists():raise RuntimeError('Preserve once R33 prepared source/configs')
    prior=json.loads((PREVIOUS/'driver-manifest.json').read_text())
    root_registration=ROOT/'artifacts/online_pair_judge_independent_rng_registration_round33_20261012.json'
    root_rule=json.loads(root_registration.read_text())
    assert root_rule['selection_seed_master']==2026103301
    assert root_rule['fixed_tasks']==[r['task']for r in prior['trials']]
    registration=dict(at=datetime.now(timezone.utc).isoformat(),phase='registered_before_any_R33_actor',
        fixed_membership=[r['task']for r in prior['trials']],acceptance_seed_master=2026103301,
        rule='2026103301 + 104729 * original public_instruction_group',
        actor_sampling_seed=2026102691,proposal_generation_seed_rule_unchanged=True,kappa=1,
        original_presentation_seed_rule_unchanged=True,judge_or_actor_model_unchanged=True,
        old8_results_already_seen_exploratory=True,revision_after_partial_R32_readout=True,
        fresh_independent_next8_unchanged=True,outcome_filter=False,new_base_actor_calls=0,
        actor_API_VM_calls=0,launch_authorized=False,
        limitation='A fixed realization is not a calibrated preference or positive gain proof; common-resource/pairwise-correctness assumptions still needed')
    registration_path=ROOT/'artifacts/online_pair_judge_independent_acceptance_registration_round33_20261012.json'
    registration_path.write_text(json.dumps(registration,indent=2)+'\n')
    shutil.copytree(PREVIOUS,SOURCE,ignore=shutil.ignore_patterns('__pycache__','*.log'))
    add=['power_agent/shared_prefix_late_preaction_mh.py','power_agent/online_pair_judge_late_preaction_round33.py',
        'scripts/online_pair_judge_support_round33.py','scripts/run_online_pair_judge_late_preaction_trial_round33.py',
        'scripts/prepare_online_pair_judge_fixed8_round33.py','scripts/queue_online_pair_judge_fixed8_round33.py',
        'scripts/verify_online_pair_judge_acceptance_round33.py']
    for name in add:shutil.copyfile(ROOT/name,SOURCE/name)
    CONFIGS.mkdir();rows=[]
    for old in prior['trials']:
        before=json.loads(Path(old['configuration']).read_text());after=copy.deepcopy(before)
        group=old['public_instruction_group'];seed=2026103301+104729*group
        name=f"online-pair-judge-late-{old['task']}-q36-round33-20261012"
        after.update(trial_name=name,trials_dir=str(TRIALS))
        after['agent'].update(name='online-pair-judge-late-preaction-mh-independent-acceptance',
            import_path='power_agent.online_pair_judge_late_preaction_round33:OnlinePairJudgeLatePreAction')
        after['agent']['kwargs'].update(experience_index_path=str(SOURCE/'data/compiled_experiences.json'),
            pair_judge_selection_seed=seed)
        assert after['agent']['kwargs']['sampling_seed']==2026102691
        assert after['agent']['kwargs']['pair_judge_presentation_seed']==before['agent']['kwargs']['pair_judge_presentation_seed']
        TrialConfig.model_validate(after)
        path=CONFIGS/(name+'.json');path.write_text(json.dumps(after,indent=2)+'\n')
        row=dict(copy.deepcopy(old),name=name,configuration=str(path),
            public_task_input_snapshot=str(SOURCE/'task_public_inputs'/old['task']),
            previous_R32_configuration=old['configuration'],previous_R32_trial=old['name'],
            configuration_differences=differences(before,after),acceptance_selection_seed=seed,
            prescribed_first_acceptance_log_uniform=math.log(random.Random(seed).random()),
            labels_already_seen_exploratory=True,pilot_scope='already_seen_old8_after_partial_R32_exploratory')
        rows.append(row)
    manifest=dict(prior,at=datetime.now(timezone.utc).isoformat(),source_snapshot=str(SOURCE),
        frozen_guide=str(SOURCE/'data/compiled_experiences.json'),trials=rows,
        prior_R32_source_snapshot=str(PREVIOUS),registration=str(root_registration),
        root_registration=str(root_registration),implementation_registration=str(registration_path),
        acceptance_selection_seed_rule=registration['rule'],
        independent_acceptance_RNG=True,actor_generation_seed_or_RNG_seed_modified=False,
        revision_after_partial_R32_readout=True,actor_launch_authorized=False,
        outcome_filename='single-tail-outcome.json',new_base_actor_trials=0)
    (SOURCE/'driver-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    names=['power_agent/shared_prefix_late_preaction_mh.py']
    diffs=''
    for name in names:
        diffs+=''.join(difflib.unified_diff((PREVIOUS/name).read_text().splitlines(True),
            (SOURCE/name).read_text().splitlines(True),fromfile='R32/'+name,tofile='R33/'+name))
    diffs+=''.join(difflib.unified_diff((PREVIOUS/'power_agent/online_pair_judge_late_preaction_round32.py').read_text().splitlines(True),
        (SOURCE/'power_agent/online_pair_judge_late_preaction_round33.py').read_text().splitlines(True),
        fromfile='R32/online_pair_judge.py',tofile='R33/online_pair_judge.py'))
    (SOURCE/'acceptance_only_source.diff').write_text(diffs)
    original=Path(manifest['original_Q36_source_snapshot'])
    backend=[p for folder in('power_agent','research')for p in(original/folder).rglob('*.py')]
    original_equal=len(backend)==77 and all(p.read_bytes()==(SOURCE/p.relative_to(original)).read_bytes()for p in backend)
    assert original_equal
    artifact=ROOT/'artifacts/online_pair_judge_fixed8_preparation_round33_20261012.json'
    artifact.write_text(json.dumps(dict(at=datetime.now(timezone.utc).isoformat(),phase='prepared_no_launch',
        source_snapshot=str(SOURCE),manifest=str(SOURCE/'driver-manifest.json'),registration=str(registration_path),
        direct_source_diff=str(SOURCE/'acceptance_only_source.diff'),rows=rows,
        original77_backends_byte_equal=original_equal,original_guide_byte_equal=(SOURCE/'data/compiled_experiences.json').read_bytes()==(PREVIOUS/'data/compiled_experiences.json').read_bytes(),
        actor_API_VM_model_calls=0,launch_authorized=False,outcome_filename='single-tail-outcome.json'),indent=2)+'\n')
    print(json.dumps(dict(artifact=str(artifact),configs=8,launches=0)))


if __name__=='__main__':main()
