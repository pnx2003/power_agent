"""Freeze a compatibility revision for pending trials, preserving live actors."""
import json
import os
from pathlib import Path
import shutil
import signal
from datetime import datetime, timezone

from harbor.models.job.config import JobConfig

ROOT = Path('/cpfs01/pnx/power_agent')
MANIFESTS = [ROOT/'artifacts/research_expanded_boundary_launch_20261011.json',
             ROOT/'artifacts/research_action_boundary_v2_launch_20261011.json']
IMPORTS = {
    'power_agent.action_boundary_value_mh:ActionBoundaryValueMH':
        'power_agent.safe_transport_action_mh:SafeActionBoundaryValueMH',
    'power_agent.base_reference_action_mh:BaseReferenceActionMH':
        'power_agent.safe_transport_action_mh:SafeBaseReferenceActionMH',
}


def main():
    changes = []
    for path in MANIFESTS:
        m = json.loads(path.read_text())
        pid = m.get('scheduler_pid')
        command = Path(f'/proc/{pid}/cmdline')
        if command.exists() and b'--schedule' in command.read_bytes():
            os.kill(pid, signal.SIGTERM)
        # Read again after stopping the controller; do not replace live child
        # configs or the source directory imported by an existing process.
        m = json.loads(path.read_text())
        for cell in m['cells']:
            if cell['status'] != 'prepared':
                continue
            cfg_path = Path(cell['config'])
            cfg = json.loads(cfg_path.read_text())
            actor = cfg['agents'][0]
            original_import = actor.get('import_path')
            if original_import not in IMPORTS:
                continue
            old_source = Path(cell.get('source_snapshot', m['source_snapshot']))
            new_source = old_source.with_name(old_source.name + '-input-logprob1')
            if not new_source.exists():
                shutil.copytree(old_source, new_source,
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
                shutil.copyfile(ROOT/'power_agent/safe_transport_action_mh.py',
                                new_source/'power_agent/safe_transport_action_mh.py')
            actor['import_path'] = IMPORTS[original_import]
            JobConfig.model_validate(cfg)
            cfg_path.write_text(json.dumps(cfg, indent=2)+'\n')
            cell.update(source_snapshot=str(new_source),
                transport_revision='input-logprob1',
                previous_transport_import=original_import,
                previous_transport_source=str(old_source))
            changes.append(dict(host=cell['host'], task=cell['task'], arm=cell['arm'],
                                config=str(cfg_path), source=str(new_source)))
        m['transport_compatibility_migration'] = 'pending_trials_frozen'
        m['transport_migrated_at'] = datetime.now(timezone.utc).isoformat()
        path.write_text(json.dumps(m, indent=2)+'\n')
    report = dict(created_at=datetime.now(timezone.utc).isoformat(), changes=changes,
        live_actor_sources_modified=False, kernel_equations_changed=False,
        numerical_protocol_changed=True,
        note='Prefill A/B echoes replace requested-token decode probabilities; '
             'all auxiliary outputs are charged, and results retain protocol revision.')
    output = ROOT/'artifacts/research_safe_transport_migration_20261011.json'
    output.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(dict(migrated_pending_trials=len(changes), report=str(output))))


if __name__ == '__main__':
    main()
