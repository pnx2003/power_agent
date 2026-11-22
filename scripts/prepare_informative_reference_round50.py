"""Prospective 18-cell screen of measured I/O projection on two eligible tasks."""
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import shutil

ROOT = Path('/cpfs01/pnx/power_agent')
OLD = ROOT / 'artifacts/direct_action_actor_source_round49_20261012'
SOURCE = ROOT / 'artifacts/informative_reference_actor_source_round50_20261013'
CONFIGS = ROOT / 'artifacts/informative_reference_configs_round50_20261013'
TRIALS = ROOT / 'artifacts/informative_reference_trials_round50_20261013'


def main():
    if SOURCE.exists() or CONFIGS.exists():
        raise RuntimeError('Preserve registered screen')
    proof = json.loads((ROOT / 'artifacts/early_reference_hook_verification_round50_20261013.json').read_text())
    assert proof['passed']
    old = json.loads((OLD / 'driver-manifest.json').read_text())
    shutil.copytree(OLD, SOURCE, ignore=shutil.ignore_patterns('__pycache__', '*.log'))
    for name in ['power_agent/public_oracle_checks.py',
        'power_agent/informative_reference_observation_agent.py',
        'scripts/run_informative_reference_trial_round50.py',
        'scripts/queue_informative_reference_round50.py']:
        shutil.copyfile(ROOT / name, SOURCE / name)
    CONFIGS.mkdir()
    eligible = {r['task']: r for r in old['trials'] if r['arm'] == 'withheld'}
    rows = []
    for seed in [2026105001, 2026105002, 2026105003]:
        for task, item in sorted(eligible.items()):
            for arm in ['feedback', 'baseline', 'withheld']:
                config = json.loads(Path(item['configuration']).read_text())
                name = f'informative-reference-{arm}-{task}-seed{seed}-round50-20261013'
                config.update(trial_name=name, trials_dir=str(TRIALS))
                config['agent'].update(name='informative-reference-observation-agent',
                    import_path='power_agent.informative_reference_observation_agent:InformativeReferenceObservationAgent')
                config['agent']['kwargs'].update(sampling_seed=seed, direct_action_mode=True,
                    cegis_arm='withheld' if arm == 'withheld' else 'feedback',
                    reference_projection='original' if arm == 'baseline' else 'minimal',
                    experience_index_path=str(SOURCE / 'data/compiled_experiences.json'))
                path = CONFIGS / (name + '.json')
                path.write_text(json.dumps(config, indent=2) + '\n')
                rows.append(dict(item, name=name, arm=arm, seed=seed, configuration=str(path),
                    execution_source_snapshot=str(SOURCE),
                    public_task_input_snapshot=str(SOURCE / 'task_public_inputs' / task),
                    driver_module='scripts.run_informative_reference_trial_round50'))
    random.Random(2026105000).shuffle(rows)
    registration = ROOT / 'artifacts/informative_reference_registration_round50_20261013.json'
    at = datetime.now(timezone.utc).isoformat()
    record = dict(at=at, phase='registered_before_any_screen_actor', fixed_cells=18,
        tasks=sorted(eligible), seeds=[2026105001, 2026105002, 2026105003],
        primary='All6 paired official rewards: minimal projection vs original projection, both DIRECT.',
        secondary='All6 paired minimal-visible vs equal-measured DIRECT withheld.',
        baseline_is_DIRECT_old_projection_not_original_THINK=True,
        decoder_weights_temperature_guide_and_checker_frozen=True,
        all_arms_measure_same_inputs=True, anchors_added_to_actual_measurement=[0,1,-1,2,-2,16,-16],
        no_task_sentinel_algorithm_or_generated_candidate_in_controller=True,
        selection='Observed IEEE nonfinite rows, measured immediate neighbors, measured small anchors; <=10 rows <=300 input tokens.',
        all18_outcomes_unknowns_costs_and_cleanup_retained=True, output_cap=8192,
        actor_seconds=510, publication_reserve_seconds=90, official_verifier_seconds=600,
        gate='Screen only: wins strictly greater than losses, valid lifecycle/accounting; otherwise stop this projection idea. Positive screen requires independent identical-source confirmation.',
        no_statistical_acceptance_from_screen=True, no_general_eight_or_89task_gain_claim=True,
        candidate_latency_secondary=True, qualification_reward_not_a_gate=True,
        hidden_verifier_used_online=False, original_official_tests_unchanged=True, Fable_calls=0,
        prior_null=str(ROOT / 'artifacts/direct_action_final_analysis_round49_20261012.json'),
        Opus_review=str(ROOT / 'artifacts/claude_opus_projection_protocol_review_round50_20261013.json'),
        rows=[{k:r[k] for k in ['name','task','arm','seed','endpoint']} for r in rows])
    registration.write_text(json.dumps(record, indent=2) + '\n')
    (SOURCE / 'driver-manifest.json').write_text(json.dumps(dict(old, at=at,
        source_snapshot=str(SOURCE), frozen_guide=str(SOURCE / 'data/compiled_experiences.json'),
        registration=str(registration), trials=rows), indent=2) + '\n')
    print(json.dumps(dict(source=str(SOURCE), fixed_cells=len(rows), launched=False)))


if __name__ == '__main__':
    main()
