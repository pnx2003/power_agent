"""Offline MH cost/decomposition audit; no prompts or task identifiers from inputs."""

from collections import defaultdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import statistics


def distribution(values):
    ordered = sorted(values)
    return dict(count=len(values), median=statistics.median(values) if values else None,
                p90=ordered[min(len(ordered)-1, int(.9*len(ordered)))] if ordered else None)


def analyze(arm):
    rows = []
    bins = defaultdict(list)
    by_task = defaultdict(list)
    alpha, temperature = arm['alpha'], arm['temperature']
    for path in Path(arm['job']).glob('*/agent/cumulative_mcmc_events.jsonl'):
        task = path.parents[1].name.rsplit('__', 1)[0]
        for line in path.open():
            if not line.endswith('\n') or '"event": "exact_token_proposal"' not in line[:120]:
                continue
            e = json.loads(line)
            suffix = e['proposed_tokens'] - e['token_cut']
            base = e['proposed_base'] - e['current_base']
            q = e['current_proposal'] - e['proposed_proposal']
            cut = math.log(e['reverse_cut_probability'] / e['forward_cut_probability'])
            row = dict(accepted=e['accepted'], generated_suffix=suffix,
                       rewound_suffix=e['current_tokens'] - e['token_cut'],
                       base_term=alpha*base, proposal_term=q, cut_term=cut,
                       temperature_mismatch_term=(alpha-1/temperature)*base,
                       log_acceptance=e['log_acceptance_ratio'],
                       wall_seconds=e['proposal_wall_seconds'])
            label = next((f'<= {limit}' for limit in (512, 2048, 8192, 32768)
                          if suffix <= limit), '> 32768')
            bins[label].append(row)
            rows.append(row)
            by_task[task].append(row)
    def summary(part):
        generated = sum(r['generated_suffix'] for r in part)
        rejected = sum(r['generated_suffix'] for r in part if not r['accepted'])
        return dict(attempts=len(part), accepts=sum(r['accepted'] for r in part),
                    generated_suffix_tokens=generated, rejected_suffix_tokens=rejected,
                    rejected_fraction=rejected/generated if generated else None,
                    acceptance_rate=sum(r['accepted'] for r in part)/len(part) if part else None,
                    log_acceptance=distribution([r['log_acceptance'] for r in part]),
                    temperature_mismatch=distribution([r['temperature_mismatch_term'] for r in part]),
                    cut_term=distribution([r['cut_term'] for r in part]),
                    proposal_wall_seconds=sum(r['wall_seconds'] for r in part))
    return dict(host=arm['host'], alpha=alpha, temperature=temperature,
                temperature_mismatch_coefficient=alpha-1/temperature,
                total=summary(rows), by_generated_suffix={k:summary(v) for k,v in bins.items()},
                by_task={k:summary(v) for k,v in by_task.items()},
                scope='all completed and running scored proposals; generated suffix length is not the retained output length')


def main():
    manifest=json.loads(Path('artifacts/v74_executable_token_launch_20261004.json').read_text())
    results=dict(at=datetime.now(timezone.utc).isoformat(),arms=[analyze(a) for a in manifest['arms']])
    Path('artifacts/v74_proposal_cost_diagnosis_20261004.json').write_text(json.dumps(results,indent=2)+'\n')
    for a in results['arms']:
        print(json.dumps({k:v for k,v in a.items() if k!='by_task'},indent=2))


if __name__=='__main__':
    main()
