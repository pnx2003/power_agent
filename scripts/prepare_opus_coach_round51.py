"""Fixed original8, four arms: paid Opus coaching and decoder controls."""
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import shutil

ROOT=Path('/cpfs01/pnx/power_agent')
OLD=ROOT/'artifacts/direct_action_actor_source_round49_20261012'
SOURCE=ROOT/'artifacts/opus_coach_actor_source_round51_20261013'
CONFIGS=ROOT/'artifacts/opus_coach_configs_round51_20261013'
TRIALS=ROOT/'artifacts/opus_coach_trials_round51_20261013'


def main():
    if SOURCE.exists() or CONFIGS.exists():
        raise RuntimeError('Preserve prospective registration')
    for name in ['early_reference_hook_verification_round51_20261013.json',
        'opus_coach_actual_backend_probe_round51_20261013.json']:
        assert json.loads((ROOT/'artifacts'/name).read_text())['passed']
    old=json.loads((OLD/'driver-manifest.json').read_text())
    shutil.copytree(OLD,SOURCE,ignore=shutil.ignore_patterns('__pycache__','*.log'))
    for name in ['power_agent/opus_action_coach_agent.py','scripts/run_opus_coach_trial_round51.py',
        'scripts/queue_opus_coach_round51.py']:
        shutil.copyfile(ROOT/name,SOURCE/name)
    CONFIGS.mkdir(); prior={r['task']:r for r in old['trials'] if r['arm']=='feedback'}
    rows=[]
    for task,item in sorted(prior.items()):
        for arm in ['feedback','withheld','direct','baseline']:
            config=json.loads(Path(item['configuration']).read_text())
            name=f'opus-coach-{arm}-{task}-seed2026105101-round51-20261013'
            config.update(trial_name=name,trials_dir=str(TRIALS))
            config['agent'].update(name='opus-action-coach-agent',
                import_path='power_agent.opus_action_coach_agent:OpusActionCoachAgent')
            kwargs=config['agent']['kwargs']
            kwargs.update(sampling_seed=2026105101, direct_action_mode=arm!='baseline',
                coach_arm={'feedback':'visible','withheld':'withheld'}.get(arm,'baseline'),
                coach_max_tokens=768, experience_index_path=str(SOURCE/'data/compiled_experiences.json'))
            if arm=='baseline':
                kwargs.update(cegis_arm='baseline',public_oracle=None)
            path=CONFIGS/(name+'.json');path.write_text(json.dumps(config,indent=2)+'\n')
            rows.append(dict(item,name=name,arm=arm,seed=2026105101,configuration=str(path),
                execution_source_snapshot=str(SOURCE),
                public_task_input_snapshot=str(SOURCE/'task_public_inputs'/task),
                driver_module='scripts.run_opus_coach_trial_round51'))
    qualification=next(r for r in rows if r['arm']=='feedback' and r['task']=='task_000006_74a36316')
    rows.remove(qualification); random.Random(2026105100).shuffle(rows); rows=[qualification]+rows
    at=datetime.now(timezone.utc).isoformat()
    registration=ROOT/'artifacts/opus_coach_registration_round51_20261013.json'
    registration.write_text(json.dumps(dict(at=at,phase='registered_before_any_R51_actor',fixed_cells=32,
        tasks=sorted(prior),seed=2026105101,
        primary='All8 original full-task paired official rewards: DIRECT+one Opus suggestion vs original THINK.',
        secondary=['All8 DIRECT+visible Opus vs DIRECT+equal-paid withheld Opus.',
            'All8 DIRECT+visible Opus vs uncoached DIRECT; all8 withheld vs uncoached DIRECT.'],
        original_R49_actor_and_public_checker_unchanged=True,R50_projection_not_included=True,
        stronger_teacher_capacity_disclosed=True,teacher='claude-opus-5-5',teacher_effort='low',
        teacher_output_cap_including_reasoning=768,teacher_max_calls_per_task=1,teacher_timeout_seconds=60,
        teacher_sees='Original public task, first executed commands, actual terminal output and public actor analysis/plan only.',
        teacher_trigger='First successfully executed non-completion action, >=2816 remaining tokens and >=65 actor seconds.',
        teacher_output_tokens_already_include_reasoning_not_double_counted=True,
        output_cap_all_models=8192,actor_seconds_including_teacher=510,publication_reserve_seconds=90,
        official_verifier_seconds=600,all32outcomes_and_unknowns_retained=True,
        physical_usage_hooks_cover_both_actor_and_teacher=True,provider_USD=None,Fable_calls=0,
        gate='No acceptance from pilot. Require positive net primary and positive net visible-vs-withheld, operative teacher in >=6 visible tasks, lifecycle/usage complete; then independent identical-source confirmation.',
        randomized_remaining_order_seed=2026105100,qualification_reward_not_a_gate=True,
        qualification_requires_teacher_return_and_exposure=True,hidden_verifier_used_online=False,
        no_89task_generalization_or_novelty_claim=True,
        Opus_choice=str(ROOT/'artifacts/claude_opus_general_budgeted_planning_round51_20261013.json'),
        rows=[{k:r[k] for k in ['name','task','arm','seed','endpoint']} for r in rows]),indent=2)+'\n')
    (SOURCE/'driver-manifest.json').write_text(json.dumps(dict(old,at=at,source_snapshot=str(SOURCE),
        frozen_guide=str(SOURCE/'data/compiled_experiences.json'),registration=str(registration),trials=rows),indent=2)+'\n')
    print(json.dumps(dict(source=str(SOURCE),fixed_cells=32,launched=False)))


if __name__=='__main__':main()
