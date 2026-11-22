"""Reload bootstrap fixes only in TB groups with no running model trajectory."""
import json
import os
import signal
import time
from pathlib import Path

R = Path('/cpfs01/pnx/power_agent')
P = R / 'artifacts/qwen35_evidence_priority_round593_20261114'

def read(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}

def live(pid):
    try:
        return Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[0] != 'Z'
    except OSError:
        return False

def actor(row):
    trial = Path(row['outcome']).parent
    return any((trial / 'agent').glob('*')) or (trial / 'physical-rpc.jsonl').exists()

def main():
    records = []
    for folder in (P / 'remaining_bench_controls609/jobs').glob('tb_*'):
        state = read(folder / 'supervisor.json')
        if not live(state.get('child_pid', 0)):
            continue
        rows = [r for r in read(folder / 'terminal_manifest.json').get('rows', []) if live(r.get('pid', 0))]
        if not rows or any(actor(r) for r in rows):
            continue
        coordinator = state['child_pid']
        os.kill(coordinator, signal.SIGSTOP)
        if any(actor(r) for r in rows):
            os.kill(coordinator, signal.SIGCONT)
            continue
        try:
            for row in rows:
                if live(row['pid']):
                    os.kill(row['pid'], signal.SIGINT)
            until = time.monotonic() + 55
            while any(live(r['pid']) for r in rows) and time.monotonic() < until:
                time.sleep(1)
            remaining = [r['pid'] for r in rows if live(r['pid'])]
            if remaining:
                records.append(dict(job=folder.name, phase='cleanup_pending', live_workers=len(remaining)))
                continue
            f = folder / 'job.json'
            job = read(f)
            counts = {}
            for row in read(folder / 'terminal_manifest.json')['rows']:
                if not actor(row):
                    counts[row['task']] = counts.get(row['task'], 0) + 1
            old = job.get('unstarted_attempt_offsets', {})
            job['unstarted_attempt_offsets'] = {**old, **{k: max(old.get(k, 0), v) for k, v in counts.items()}}
            f.write_text(json.dumps(job, indent=2))
            os.kill(state['supervisor_pid'], signal.SIGTERM)
            records.append(dict(job=folder.name, phase='reloading', interrupted_bootstrap_only=len(rows),
                                valid_results_retained=len(read(folder / 'terminal_scores.json').get('scores', {}))))
        finally:
            if live(coordinator):
                os.kill(coordinator, signal.SIGCONT)
    output = dict(at=time.time(), jobs=records)
    (P / 'tb_bootstrap_repair611/roll.json').write_text(json.dumps(output, indent=2))
    print(json.dumps(output))

if __name__ == '__main__':
    main()
