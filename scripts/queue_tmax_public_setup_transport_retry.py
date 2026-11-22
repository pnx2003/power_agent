"""One bounded environment retry after real terminal cleanup and wheel readiness."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path('/cpfs01/pnx/power_agent')
TASK = 'task_000001_1a03ebc5'
ORIGINAL = ROOT / 'artifacts/tmax_training_environment_probe_build_compat_retry_20261011.json'
WHEELS = [ROOT / 'artifacts/tmax_public_setup_wheel_cache_20261011' / attempt / 'manifest.json'
          for attempt in (TASK, TASK + '_local_proxy_fallback')]
OUTPUT = ROOT / 'artifacts/tmax_public_setup_transport_retry_queue_20261011.json'


def main():
    report = dict(started_at=datetime.now(timezone.utc).isoformat(), pid=os.getpid(),
                  phase='waiting_for_original_cleanup_and_native_target_wheels', model_calls=0,
                  max_retries=1, task=TASK)
    def save():
        OUTPUT.write_text(json.dumps(report, indent=2) + '\n')
    save()
    while True:
        original = json.loads(ORIGINAL.read_text())['tasks'][TASK]
        attempts = [(path, json.loads(path.read_text())) for path in WHEELS if path.exists()]
        ready = [(path, row) for path, row in attempts if row['phase'] == 'ready_for_native_install'
                 and row['all_wheels_native_tag_compatible']]
        terminal = original['phase'] in ('error', 'native_checks_completed') and original['cleanup_complete']
        if terminal and original.get('passed'):
            report.update(phase='not_needed_original_canary_passed')
            save(); return
        if attempts and all(row['phase'] == 'download_or_target_error' for _, row in attempts):
            report.update(phase='waiting_for_download_repair', download_manifests=[str(path) for path, _ in attempts])
            save(); return
        if terminal and ready:
            selected, wheels = min(ready, key=lambda item: item[1]['ended_at'])
            command = [sys.executable, '-u', '-m', 'scripts.probe_tmax_training_environment',
                       '--run-label', 'local_wheels_retry', '--task', TASK, '--retry-original-public-setup',
                       '--public-setup-wheel-manifest', str(selected)]
            with (ROOT / 'logs/tmax_training_environment_probe_local_wheels_retry_20261011.log').open('a') as log:
                process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                           stdin=subprocess.DEVNULL, start_new_session=True, cwd=ROOT)
            report.update(phase='started_one_bounded_retry', retry_pid=process.pid,
                          original_phase=original['phase'], original_cleanup_confirmed=True,
                          native_wheel_manifest=str(selected), command=command,
                          started_retry_at=datetime.now(timezone.utc).isoformat())
            save(); print(json.dumps(report), flush=True); return
        time.sleep(15)


if __name__ == '__main__':
    main()
