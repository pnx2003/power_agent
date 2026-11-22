"""Freeze a current readout and score every unfinished registered task as zero."""
import collections
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

import numpy as np

R = Path('/cpfs01/pnx/power_agent')
sys.path.insert(0, str(R))
from scripts.analyze_evidence_round593 import read, score_rows

D = R/'artifacts/paper_confirmation_round628_20261121'


def main():
    started = time.time()
    registration = read(D/'registration.json')
    seeds = registration['seeds']
    repairs = read(R/'artifacts/claw_execution_audit_round630_20261122/dependency_repair/registration.json')
    overrides = {}
    for job in repairs['jobs']:
        values = score_rows(read(Path(job['folder'])/'job.json'))
        if values:
            overrides[job['original_id']] = values
    observed = collections.defaultdict(lambda: collections.defaultdict(dict))
    expected = collections.defaultdict(set)
    sources = []
    for job in registration['jobs']:
        spec = read(Path(job['folder'])/'job.json')
        key = (job['domain'], job['partition'], job['arm'])
        expected[key].update(spec['tasks'])
        values = overrides.get(job['id'])
        if values is None:
            values = score_rows(spec)
        observed[key][job['seed']].update(values)
        sources.append(dict(id=job['id'], folder=job['folder'], values=values,
                            dependency_repair_used=job['id'] in overrides))
    for arm in ['fcd', 'matched_static', 'separate_phases']:
        full = ('automation', 'full', arm)
        for partition in ['stratified120', 'remaining480']:
            key = ('automation', partition, arm)
            expected[full].update(expected[key])
            for seed in seeds:
                observed[full][seed].update(observed[key][seed])
    filled, rows = {}, []
    for key in expected:
        filled[key] = {}
        per_seed = {}
        for seed in seeds:
            values = observed[key][seed]
            missing = sorted(expected[key] - values.keys())
            assert not (values.keys() - expected[key])
            if key[0] == 'claw':
                assert not missing, 'Claw scenario round denominators must remain intact'
            filled[key][seed] = {task: values.get(task, (0., 1.))
                                  for task in sorted(expected[key])}
            outcomes = filled[key][seed].values()
            score = sum(v[0] for v in outcomes) / sum(v[1] for v in outcomes)
            per_seed[str(seed)] = dict(completed=len(values), planned=len(expected[key]),
                zero_filled_tasks=missing, score=score)
        rows.append(dict(domain=key[0], partition=key[1], arm=key[2],
            mean=float(np.mean([v['score'] for v in per_seed.values()])),
            zero_filled=sum(len(v['zero_filled_tasks']) for v in per_seed.values()),
            planned=len(expected[key])*len(seeds), seeds=per_seed))
    comparisons = []
    rng = np.random.default_rng(6313101)
    for domain, partition, controls in [
        ('claw', 'full', ['matched_static', 'random_timing']),
        ('automation', 'full', ['matched_static', 'separate_phases']),
        ('automation', 'stratified120', ['matched_static', 'separate_phases'])]:
        for control in controls:
            keys = [(domain, partition, arm) for arm in ['fcd', control]]
            tasks = sorted(expected[keys[0]])
            assert set(tasks) == expected[keys[1]]
            arrays = [np.array([[filled[k][s][t] for t in tasks] for s in seeds],
                               dtype=float) for k in keys]
            def difference(si, ti):
                scores = []
                for a in arrays:
                    sample = a[si[:, None], ti[None, :], :]
                    scores.append(np.mean(sample[:, :, 0].sum(1) / sample[:, :, 1].sum(1)))
                return float(scores[0] - scores[1])
            task_draws, crossed_draws = [], []
            for _ in range(10000):
                ti = rng.integers(0, len(tasks), len(tasks))
                task_draws.append(difference(np.arange(len(seeds)), ti))
                crossed_draws.append(difference(rng.integers(0, len(seeds), len(seeds)), ti))
            comparisons.append(dict(domain=domain, partition=partition, control=control,
                delta=difference(np.arange(len(seeds)), np.arange(len(tasks))),
                delta_by_seed={str(s): difference(np.array([i]), np.arange(len(tasks)))
                               for i, s in enumerate(seeds)},
                paired_task_percentile95=np.quantile(task_draws, [.025, .975]).tolist(),
                crossed_seed_task_percentile95=np.quantile(crossed_draws, [.025, .975]).tolist(),
                replicates=10000,
                candidate_zero_filled=sum(t not in observed[keys[0]][s] for s in seeds for t in tasks),
                control_zero_filled=sum(t not in observed[keys[1]][s] for s in seeds for t in tasks)))
    baseline = read(R/'artifacts/method_recovery_round627_20261121/base_reference.json')
    historical = []
    for row in rows:
        if row['arm'] != 'fcd' or row['partition'] != 'full':
            continue
        base = baseline['all_complete_base_means'][row['domain']]
        historical.append(dict(domain=row['domain'], fcd=row['mean'],
            historical_base=base['mean'], delta=row['mean']-base['mean'],
            historical_seeds=base['seeds'], comparison='Descriptive, different seeds; not a new paired Base comparison.'))
    timestamp = datetime.fromtimestamp(started, timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    output = D/('zero_fill_snapshot_'+timestamp)
    output.mkdir()
    result = dict(read_started_utc=timestamp, read_finished_epoch=time.time(),
        policy='At this readout all missing registered outcomes score zero on the full roster. All three fixed seeds retained. Original logs and running jobs unchanged. Completed Claw dependency repairs replace their affected original outcomes.',
        interpretation='Snapshot zero imputation includes execution completion differences. A positive gap against a less-complete control may reflect queue progress as well as policy quality. This does not predict the final gap after pending controls finish.',
        rows=rows, comparisons=comparisons, historical_base_comparisons=historical)
    (output/'results.json').write_text(json.dumps(result, indent=2)+'\n')
    (output/'observed_outcomes.json').write_text(json.dumps(sources, indent=2)+'\n')
    print(json.dumps(dict(output=str(output), rows=[{k:v for k,v in row.items() if k!='seeds'}
        for row in rows], comparisons=comparisons, historical=historical), indent=2))


if __name__ == '__main__':
    main()
