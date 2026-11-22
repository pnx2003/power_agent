"""Read local clients and sampler health without exposing prompts or credentials."""

from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path


def inspect(arm):
    job = Path(arm['job'])
    pid = arm.get('pid')
    proc = Path(f'/proc/{pid}') if pid else None
    alive = bool(proc and proc.exists() and proc.joinpath('stat').read_text().split()[2] != 'Z')
    result = job / 'result.json'
    stats = json.loads(result.read_text())['stats'] if result.exists() else {}
    counts = Counter()
    configurations = []
    for path in job.glob('*/agent/cumulative_mcmc_events.jsonl'):
        for line in path.open():
            # A running writer can leave its last JSON line incomplete.
            if not line.endswith('\n'):
                continue
            event = json.loads(line)
            name = event['event']
            counts[name] += 1
            if name == 'executable_sampler_configuration':
                configurations.append(dict(trial=path.parents[1].name,
                    **{key: event[key] for key in ('fixed_alpha', 'proposal_temperature',
                            'transition_cache_size', 'historical_boundary_limit', 'cut_masses')}))
    return dict(host=arm['host'], alpha=arm['alpha'], temperature=arm['temperature'],
                alive=alive, pid=pid, stats={k: v for k, v in stats.items() if k != 'evals'},
                event_counts=dict(counts), runtime_configurations=configurations)


def main():
    path = Path('artifacts/v74_executable_token_launch_20261004.json')
    manifest = json.loads(path.read_text())
    report = dict(at=datetime.now(timezone.utc).isoformat(),
                  arms=[inspect(arm) for arm in manifest['arms']])
    Path('artifacts/v74_initial_health_20261004.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
