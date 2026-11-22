"""Resume frozen seed111 SkillsBench jobs on one explicit local model endpoint."""
import json
import os
from pathlib import Path
import sys

ROOT = Path('/cpfs01/pnx/power_agent')
sys.path.insert(0, str(ROOT))
from scripts import run_qwen36_progress_round378 as runner

runner.POLICIES = (*runner.POLICIES, 'fixed_t080_p050', 'typed_no_loop',
                   'ablate_adaptive_strength', 'ablate_precision_action')
original_gateway = runner.gateway_benchmark


def resume_gateway(args, plan, folder, endpoints):
    # Called after the existing per-job coordinator lock has been acquired.
    manifest_path = folder/'manifest.json'
    overrides = runner.R/'environment_overrides_round390'
    if overrides.exists():
        link = folder/'environment_overrides_round320'
        if link.is_symlink():
            link.unlink()
            link.symlink_to(overrides)
    if manifest_path.exists():
        manifest = runner.read(manifest_path)
        for row in manifest['rows']:
            if not row.get('valid') and row['phase'] not in ('running', 'resource_blocked'):
                row.update(phase='queued', attempt_limit=len(row.get('attempts', []))+2)
        runner.write(manifest_path, manifest)
        # Reuse existing VM relays, directing their local consumers to this gateway.
        for path in (folder/'private').glob('thought05-*.json'):
            config = runner.read(path)
            if 'model_gateway' in config:
                config['model_gateway'] = f'http://127.0.0.1:{args.gateway_port}'
                runner.write(path, config)
                path.chmod(0o600)
    return original_gateway(args, plan, folder, endpoints)


runner.gateway_benchmark = resume_gateway

if __name__ == '__main__':
    if sys.executable != runner.GATEWAY_PYTHON:
        os.execve(runner.GATEWAY_PYTHON,
                  [runner.GATEWAY_PYTHON, __file__, *sys.argv[1:]], runner.environment())
    runner.main()
