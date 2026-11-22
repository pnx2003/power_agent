"""Read actual role progress and summarize the registered pair once complete."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path('/cpfs01/pnx/power_agent')
INITIAL = ROOT / 'artifacts/rl_published_pair_token_diagnostic_dtype_readback_round32_20261012'
RL = ROOT / 'artifacts/rl_published_pair_token_diagnostic_RL500_serialization_refill1_round32_20261012'
OUT = ROOT / 'artifacts/same_context_density_pair_observer_round32_20261012.json'


def main():
    if OUT.exists():
        raise RuntimeError('Preserve original observer receipt')
    while True:
        roles = {}
        for role, directory in [('published_start', INITIAL), ('RL500', RL)]:
            actual = json.loads((directory / (role + '_forward_manifest.json')).read_text())
            proc = Path('/proc') / str(actual['pid'])
            state = (proc / 'status').read_text().split('State:')[1].splitlines()[0].strip() if proc.exists() else 'missing'
            roles[role] = dict(actual_manifest=str(directory / (role + '_forward_manifest.json')),
                pid=actual['pid'], actual_proc_state=state, phase=actual['phase'],
                completed_rows=actual['completed_rows'], error=actual.get('error'),
                last_forward_wall_seconds=actual.get('last_forward_wall_seconds'))
        complete = all(r['phase'] == 'completed_one_role_same_context_scoring' and r['completed_rows'] == 64 for r in roles.values())
        failed = any(r['phase'] == 'failed_no_automatic_retry' or (r['actual_proc_state'] == 'missing' and r['completed_rows'] != 64) for r in roles.values())
        report = dict(at=datetime.now(timezone.utc).isoformat(), observer_pid=os.getpid(),
            phase='actual_pair_complete' if complete else 'actual_role_failure_preserved' if failed else 'actual_roles_running',
            roles=roles, GPU_API_VM_download_fit_calls=0, automatic_actor_or_forward_retries=False)
        temp = OUT.with_suffix('.tmp')
        temp.write_text(json.dumps(report, indent=2) + '\n'); temp.replace(OUT)
        if complete:
            result = subprocess.run([sys.executable, '-m', 'scripts.summarize_same_context_token_density_round32',
                '--directory', str(RL), '--initial-directory', str(INITIAL)], cwd=ROOT, capture_output=True, text=True)
            report.update(readout_exit_code=result.returncode, readout_stdout=result.stdout,
                readout_stderr=result.stderr, readout=str(RL / 'paired_density_descriptive_readback.json'))
            OUT.write_text(json.dumps(report, indent=2) + '\n')
            return
        if failed:
            return
        time.sleep(180)


if __name__ == '__main__':
    main()
