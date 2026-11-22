"""Promote the dependency fix after one real pilot response; never stop model runs."""
import json
import os
from pathlib import Path
import signal
import time

ROOT = Path('/cpfs01/pnx/power_agent')
RUN = ROOT / 'artifacts/tb_bootstrap_recovery_round449_20261031'
EIGHT = ROOT / 'artifacts/eight_node_round428_20261030'
PILOT = ROOT / 'artifacts/main_ablation_round404_20261027/local/campaign/jobs/terminalbench_ablate_tb_no_loop404_s111'


def read(path):
    return json.loads(path.read_text())


def write(value):
    value.update(at=time.time(), pid=os.getpid())
    temp = RUN / 'status.tmp'
    temp.write_text(json.dumps(value, indent=2) + '\n')
    temp.replace(RUN / 'status.json')


def main():
    RUN.mkdir(parents=True, exist_ok=True)
    started = time.time()
    while time.time() - started < 1800:
        rows = read(PILOT / 'terminal_manifest.json')['rows']
        pilot = next(r for r in reversed(rows) if r['task'] == 'torch-pipeline-parallelism')
        directory = Path(pilot['outcome']).parent
        deferred = (directory / 'cpython-cache-deferred-round449.json').exists()
        rpc = directory / 'physical-rpc.jsonl'
        successful = False
        if rpc.exists():
            for line in rpc.read_text().splitlines(keepends=True):
                if line.endswith('\n') and json.loads(line).get('status') == 200:
                    successful = True
                    break
        if deferred and successful:
            break
        write(dict(phase='waiting_for_pilot_response', pilot=pilot['name'],
                   cache_deferred=deferred, native_response_received=successful))
        time.sleep(15)
    else:
        write(dict(phase='pilot_not_confirmed', other_trials_interrupted=False))
        return

    promoted, preserved = [], []
    registration = read(EIGHT / 'registration.json')
    for job in registration['jobs']:
        if not job.get('cache_transport_round448'):
            continue
        folder = Path(job['folder'])
        manifest = read(folder / 'terminal_manifest.json')
        selected = read(folder / 'terminal_scores.json')['scores']
        tasks = sorted(set(manifest['job']['tasks']) - set(selected))
        for task in tasks:
            row = next(r for r in reversed(manifest['rows']) if r['task'] == task)
            trial = Path(row['outcome']).parent
            proc = Path('/proc/' + str(row.get('pid', 0)))
            marker = trial / 'infrastructure_interruption_round449.json'
            if (trial / 'cpython-cache-deferred-round449.json').exists():
                continue
            if marker.exists() or not proc.exists():
                continue
            requests = trial / 'native_public_progress_requests_round225.jsonl'
            if requests.exists() and requests.stat().st_size:
                preserved.append(dict(task=task, job=job['id'], reason='model_execution_started'))
                continue
            if not Path(row['outcome']).exists() or read(Path(row['outcome'])).get('phase') != 'admitted':
                continue
            try:
                command = (proc / 'cmdline').read_bytes()
            except FileNotFoundError:
                continue
            if row['name'].encode() not in command:
                continue
            receipt = dict(at=time.time(), task=task, job=job['id'], pid=row['pid'],
                model_requests=0, reason='Pilot confirmed cache deferral; graceful infrastructure-only restart before first model request',
                pilot=pilot['name'], prior_attempt_retained=True)
            marker.write_text(json.dumps(receipt, indent=2) + '\n')
            try:
                os.kill(row['pid'], signal.SIGINT)
                promoted.append(receipt)
            except ProcessLookupError:
                pass
    write(dict(phase='promoted', pilot=pilot['name'], pilot_native_response_verified=True,
        graceful_restarts=promoted, preserved_model_runs=preserved,
        official_assertions_and_test_timeouts_unchanged=True))


if __name__ == '__main__':
    main()
