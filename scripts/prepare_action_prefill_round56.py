"""Fixed original8: action prefix versus DIRECT and original THINK."""
from datetime import datetime,timezone
import json
from pathlib import Path
import random
import shutil

ROOT=Path('/cpfs01/pnx/power_agent')
OLD=ROOT/'artifacts/direct_action_actor_source_round49_20261012'
SOURCE=ROOT/'artifacts/action_prefill_actor_source_round56_20261013'
CONFIGS=ROOT/'artifacts/action_prefill_configs_round56_20261013'
TRIALS=ROOT/'artifacts/action_prefill_trials_round56_20261013'


def main():
    if SOURCE.exists()or CONFIGS.exists():raise RuntimeError('Preserve prospective registration')
    for name in ['early_reference_hook_verification_round56b_20261013.json',
        'action_prefill_actual_backend_probe_round56b_20261013.json']:
        assert json.loads((ROOT/'artifacts'/name).read_text())['passed']
    old=json.loads((OLD/'driver-manifest.json').read_text())
    shutil.copytree(OLD,SOURCE,ignore=shutil.ignore_patterns('__pycache__','*.log'))
    for name in ['power_agent/action_prefill_reference_agent.py',
        'scripts/run_action_prefill_trial_round56.py','scripts/queue_action_prefill_round56.py']:
        shutil.copyfile(ROOT/name,SOURCE/name)
    CONFIGS.mkdir();prior={r['task']:r for r in old['trials']if r['arm']=='feedback'};rows=[]
    for task,item in sorted(prior.items()):
        for arm in ['feedback','direct','baseline']:
            config=json.loads(Path(item['configuration']).read_text())
            name=f'action-prefill-{arm}-{task}-seed2026105601-round56-20261013'
            config.update(trial_name=name,trials_dir=str(TRIALS))
            config['agent'].update(name='action-prefill-reference-agent',
                import_path='power_agent.action_prefill_reference_agent:ActionPrefillReferenceAgent')
            kwargs=config['agent']['kwargs'];kwargs.update(sampling_seed=2026105601,
                action_prefill_mode=arm=='feedback',direct_action_mode=arm!='baseline',
                experience_index_path=str(SOURCE/'data/compiled_experiences.json'))
            if arm=='baseline':kwargs.update(cegis_arm='baseline',public_oracle=None)
            path=CONFIGS/(name+'.json');path.write_text(json.dumps(config,indent=2)+'\n')
            rows.append(dict(item,name=name,arm=arm,seed=2026105601,configuration=str(path),
                execution_source_snapshot=str(SOURCE),public_task_input_snapshot=str(SOURCE/'task_public_inputs'/task),
                driver_module='scripts.run_action_prefill_trial_round56'))
    first=next(r for r in rows if r['arm']=='feedback'and r['task']=='task_000007_eadb8636')
    rows.remove(first);random.Random(2026105600).shuffle(rows);rows=[first]+rows
    at=datetime.now(timezone.utc).isoformat();registration=ROOT/'artifacts/action_prefill_registration_round56_20261013.json'
    registration.write_text(json.dumps(dict(at=at,phase='registered_before_any_full_task',fixed_cells=24,
        tasks=sorted(prior),seed=2026105601,primary='All8paired official rewards: input-action-prefix vs unpaid DIRECT.',
        secondary='All8paired official rewards: input-action-prefix vs original THINK.',
        input_prefix='{"analysis":"","plan":"","commands":[{"keystrokes":"',
        input_prefix_not_sampled_or_output_charged=True,no_invented_token_IDs_or_logprobs=True,
        density_scope='Native physical suffix conditional on fixed input schema prefix and context; MH0; no normalized original wholeJSON density claim.',
        mode_change_disclosed=True,all_original_tasks_and_failed_cases_retained=True,
        frozen_weights_guide_temperature_resources_and_public_checker=True,
        same_original_public_IO_in_prefill_and_DIRECT=True,R50_projection_not_added=True,
        no_teacher_call_per_task=True,Fable_calls=0,all_returned_output_cap=8192,
        actor_seconds=510,publication_reserve_seconds=90,official_verifier_seconds=600,
        randomized_remaining_order_seed=2026105600,first_qualification_reward_not_a_gate=True,
        no_probe_grade_threshold_or_task_selection=True,original_tests_unchanged=True,hidden_grader_used_online=False,
        gate='No acceptance from pilot. Require positive conservative net over unpaidDIRECT and originalTHINK, all grades/charges/cleanup verified, then frozen-source prospective confirmation.',
        prior_native_ABI_failure_retained='artifacts/action_prefill_first_ABI_failure_round56_20261013.json',
        corrected_native_ABI='artifacts/action_prefill_actual_backend_probe_round56b_20261013.json',
        Opus_review='artifacts/claude_opus_coach_complete_general_prefill_review_round55_20261013.json',
        unsupported_Opus_inference='R51 did not isolate the value of student JSONanalysis; field-removal remains a hypothesis.',
        no_89task_or_novelty_claim=True,rows=[{k:r[k]for k in ['name','task','arm','seed','endpoint']}for r in rows]),indent=2)+'\n')
    (SOURCE/'driver-manifest.json').write_text(json.dumps(dict(old,at=at,source_snapshot=str(SOURCE),
        frozen_guide=str(SOURCE/'data/compiled_experiences.json'),registration=str(registration),trials=rows),indent=2)+'\n')
    print(json.dumps(dict(source=str(SOURCE),fixed_cells=24,launched=False)))


if __name__=='__main__':main()
