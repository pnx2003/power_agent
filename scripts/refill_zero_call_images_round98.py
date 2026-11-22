"""Preserve ungraded zero-call image failures inside the owning coordinator."""
import copy
from datetime import datetime, timezone
import json
from pathlib import Path

from scripts.shared_endpoint_actor_reservations import process_live
from scripts.tb21_grounded_repair_round73 import write


def eligible(row, outcome):
    error = outcome.get('original_exception') or {}
    return (row['phase'] == 'driver_terminal' and not process_live(row.get('pid'))
            and outcome.get('phase') == 'terminal' and outcome.get('raw_reward') is None
            and outcome.get('physical_RPC', {}).get('requests') == 0
            and outcome.get('cleanup_complete') is True
            and 'Explicit original-image transports failed' in error.get('exception_message', ''))


def recover(coordinator, manifest, rows, max_retries=2):
    replacements = []
    for row in rows:
        if row['phase'] != 'driver_terminal':
            continue
        path = Path(row['outcome'])
        outcome = json.loads(path.read_text())
        if not eligible(row, outcome):
            continue
        base, separator, previous_attempt = row['name'].partition('_environment_refill')
        attempt = int(previous_attempt) + 1 if separator else 1
        if attempt > max_retries:
            continue
        name = base + f'_environment_refill{attempt}'
        config_path = Path(row['configuration']).with_name(name + '.json')
        if config_path.exists():
            raise RuntimeError('Preserve existing recovery configuration and attempt')
        original = json.loads(Path(row['configuration']).read_text())
        config = copy.deepcopy(original)
        config['trial_name'] = name
        config['agent']['concurrency_group'] = name
        restored = copy.deepcopy(config)
        restored['trial_name'] = original['trial_name']
        restored['agent']['concurrency_group'] = original['agent']['concurrency_group']
        assert restored == original
        new = copy.deepcopy(next(r for r in manifest['rows'] if r['name'] == row['name']))
        new.update(name=name, configuration=str(config_path),
                   outcome=str(path.parent.parent / name / 'outcome.json'),
                   phase='registered', replaces_unscored_attempt=row['name'])
        replacements.append((row, new, config))
    if not replacements:
        return 0
    at = datetime.now(timezone.utc).isoformat()
    tag = replacements[0][1]['name']
    evidence = coordinator.ROOT / 'artifacts' / (tag + '_automatic_recovery.json')
    backup = coordinator.MANIFEST.with_name(coordinator.MANIFEST.stem + '.before_' + tag + '.json')
    backup.write_bytes(coordinator.MANIFEST.read_bytes())
    for old, new, config in replacements:
        write(Path(new['configuration']), config)
        manifest.setdefault('infrastructure_attempts', []).append(dict(
            task=old['task'], arm=old['arm'], row=copy.deepcopy(old), replacement=new['name'],
            reason='No official grade; zero model requests; original-image transport failed; cleanup complete. Same configuration except trial/group names.'))
        manifest['rows'] = [copy.deepcopy(new) if r['name'] == old['name'] else r for r in manifest['rows']]
        rows[:] = [copy.deepcopy(new) if r['name'] == old['name'] else r for r in rows]
    write(coordinator.MANIFEST, manifest)
    write(evidence, dict(at=at, coordinator_pid=__import__('os').getpid(),
        coordinator_not_restarted=True, running_workers_not_interrupted=True,
        maximum_image_retries=max_retries, graded_trials_retried=0,
        method_or_environment_configuration_changed=False,
        manifest_backup=str(backup), replacements=[dict(task=old['task'], arm=old['arm'],
            failed_attempt_outcome=old['outcome'], replacement=new['name']) for old,new,_ in replacements]))
    return len(replacements)
