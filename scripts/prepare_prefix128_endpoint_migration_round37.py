"""Preserve the R36 policy and register its first real trials on live endpoints."""
import copy
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil

from harbor.models.trial.config import TrialConfig
from scripts.prepare_shared_prefix_late_preaction_fixed8_round31 import differences
from scripts.prefix128_support_round36 import native_proof, validate_public_inputs

ROOT = Path('/cpfs01/pnx/power_agent')
OLD = ROOT / 'artifacts/prefix128_actor_source_round36_20261012'
SOURCE = ROOT / 'artifacts/prefix128_actor_source_round37_20261012'
CONFIGS = ROOT / 'artifacts/prefix128_controlled_configs_round37_20261012'
TRIALS = ROOT / 'artifacts/prefix128_controlled_trials_round37_20261012'
REGISTRATION = ROOT / 'artifacts/prefix128_endpoint_migration_registration_round37_20261012.json'
RECEIPT = ROOT / 'artifacts/prefix128_endpoint_migration_preparation_round37_20261012.json'


def main():
    if SOURCE.exists() or CONFIGS.exists() or REGISTRATION.exists():
        raise RuntimeError('Preserve the existing migration; this preparation is once only')
    old = json.loads((OLD / 'driver-manifest.json').read_text())
    if (ROOT / 'artifacts/prefix128_controlled_owned_queue_round36_20261012.json').exists():
        raise RuntimeError('Original experiment already launched; inspect its results first')
    shutil.copytree(OLD, SOURCE, ignore=shutil.ignore_patterns('__pycache__', '*.log'))
    CONFIGS.mkdir()
    # Only control-file output/source paths move. Actor, native backend and seeds stay byte-identical.
    for name in ('scripts/run_prefix128_trial_round36.py', 'scripts/queue_prefix128_controlled_round36.py'):
        path = SOURCE / name
        path.write_text(path.read_text().replace('_round36_20261012', '_round37_20261012'))
    rows = []
    checks = []
    tasks = sorted({r['task'] for r in old['trials']})
    original = {(r['task'], r['arm']): r for r in old['trials']}
    for task in tasks:
        for arm in ('pair_mh', 'same_paid_neutral'):
            before_item = original[task, arm]
            before = json.loads(Path(before_item['configuration']).read_text())
            after = copy.deepcopy(before)
            group = before_item['public_instruction_group']
            host = 145 if (group % 2 == 0) == (arm == 'pair_mh') else 152
            endpoint = f'http://109.22.128.{host}:18600/v1'
            name = before_item['name'].replace('round36', 'round37')
            after.update(trial_name=name, trials_dir=str(TRIALS))
            after['agent']['kwargs'].update(api_base=endpoint,
                experience_index_path=str(SOURCE / 'data/compiled_experiences.json'))
            changes = differences(before, after)
            assert {r['path'] for r in changes} == {
                'trial_name', 'trials_dir', 'agent.kwargs.api_base', 'agent.kwargs.experience_index_path'}
            TrialConfig.model_validate(after)
            configuration = CONFIGS / (name + '.json')
            configuration.write_text(json.dumps(after, indent=2) + '\n')
            item = dict(copy.deepcopy(before_item), name=name, configuration=str(configuration),
                endpoint=endpoint, public_task_input_snapshot=str(SOURCE / 'task_public_inputs' / task),
                migration_from_configuration=before_item['configuration'],
                migration_configuration_differences=changes)
            rows.append(item)
    manifest = dict(copy.deepcopy(old), at=datetime.now(timezone.utc).isoformat(),
        source_snapshot=str(SOURCE), frozen_guide=str(SOURCE / 'data/compiled_experiences.json'),
        registration=str(REGISTRATION), trials=rows, aggregate_model_admission_cap=8,
        original_R36_manifest=str(OLD / 'driver-manifest.json'),
        model_API_VM_actor_launch_authorized=True,
        authorization='User asked to continue verification; mainly Codex and Opus5.5, minimize Fable.')
    for item in rows:
        configuration, _, public = validate_public_inputs(manifest, item)
        proof = native_proof(manifest, configuration, launch=True)
        checks.append(dict(name=item['name'], native_ready=proof['ready'], public_ready=public,
            administrative_differences=item['migration_configuration_differences']))
    unchanged = [p for folder in ('power_agent', 'research') for p in (OLD / folder).rglob('*.py')]
    assert all(p.read_bytes() == (SOURCE / p.relative_to(OLD)).read_bytes() for p in unchanged)
    assert (OLD / 'data/compiled_experiences.json').read_bytes() == (SOURCE / 'data/compiled_experiences.json').read_bytes()
    registration = dict(at=datetime.now(timezone.utc).isoformat(),
        phase='registered_before_first_prefix_actor', parent=old['registration'],
        reason='Original 148/153/157 ports refuse connections; 145/152 serve Qwen3.6-35B-A3B.',
        tasks=tasks, fixed_cells=16, original_seeds_budget_policy_preserved=True,
        arm_endpoint_assignment=[{k:r[k] for k in ('name', 'task', 'arm', 'endpoint', 'public_instruction_group')} for r in rows],
        admission_order='Task pairs interleaved; complementary endpoint assignment, four per endpoint, eight total.',
        same_model_ID_and_model_tokenizer_path_observed=True,
        identical_service_build_or_physical_sampling_law_proven=False,
        original_baseline_reused=8, new_base_calls=0, fable_calls=0,
        scope='Seen-task exploratory pilot; independent realized candidate pools, not paired physical counterfactuals.',
        administrative_fields=['trial_name', 'trials_dir', 'api_base', 'experience_index_path'],
        source_snapshot=str(SOURCE), actor_launches=0)
    REGISTRATION.write_text(json.dumps(registration, indent=2) + '\n')
    (SOURCE / 'driver-manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    (SOURCE / 'controlled_protocol_registration.json').write_text(json.dumps(registration, indent=2) + '\n')
    receipt = dict(at=datetime.now(timezone.utc).isoformat(), phase='prepared_not_launched',
        source_snapshot=str(SOURCE), manifest=str(SOURCE / 'driver-manifest.json'),
        registered_cells=16, unchanged_actor_and_backend_files=len(unchanged),
        actor_backend_and_guide_byte_equal=True, native_public_checks=checks,
        original_R36_preserved=True, model_API_VM_actor_calls=0)
    RECEIPT.write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps({k:v for k,v in receipt.items() if k != 'native_public_checks'}))


if __name__ == '__main__':
    main()
