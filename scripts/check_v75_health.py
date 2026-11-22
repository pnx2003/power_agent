"""Inspect v75 clients and their actual sampler configuration."""

from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path


def inspect_arm(arm):
    job=Path(arm['job'])
    proc=Path(f"/proc/{arm.get('pid')}")
    alive=proc.exists() and proc.joinpath('stat').read_text().split()[2]!='Z'
    result=job/'result.json'
    stats=json.loads(result.read_text())['stats'] if result.exists() else {}
    counts=Counter()
    configurations=[]
    for path in job.glob('*/agent/cumulative_mcmc_events.jsonl'):
        for line in path.open():
            if not line.endswith('\n'):
                continue
            kind=line.split('"',4)[3]
            counts[kind]+=1
            if kind=='cost_aware_sampler_configuration':
                e=json.loads(line)
                configurations.append(dict(trial=path.parents[1].name,
                    **{k:e[k] for k in ('fixed_alpha','proposal_temperature','transition_cache_size',
                                       'cut_parameters','boundary_thinning','mh_rule')}))
    return dict(host=arm['host'],temperature=arm['temperature'],alpha=arm['alpha'],
                alive=alive,pid=arm.get('pid'),stats={k:v for k,v in stats.items() if k!='evals'},
                events=dict(counts),runtime_configurations=configurations)


def main():
    m=json.loads(Path('artifacts/v75_cost_aware_token_launch_20261004.json').read_text())
    r=dict(at=datetime.now(timezone.utc).isoformat(),arms=[inspect_arm(a) for a in m['arms']])
    Path('artifacts/v75_initial_health_20261004.json').write_text(json.dumps(r,indent=2)+'\n')
    print(json.dumps(r,indent=2))


if __name__=='__main__':
    main()
