"""Run registered development jobs, then freeze winners for full three-seed checks."""
import json
from pathlib import Path
import statistics
import time

from scripts.prepare_fcd_refinement_round614 import D, clone, prepare, read


def main():
    from scripts import queue_evidence_round593 as queue
    from scripts.assess_automation_tuning_round493 import outcomes
    from scripts.audit_paired_evidence_round608 import scores
    prepare()
    protocol = read(D / 'protocol.json')
    queue.D = D
    queue.main()
    development = {}
    confirmation = []
    for bench in ['automation', 'skills']:
        values = {}
        specs = {}
        for job in protocol['jobs']:
            if job.get('domain') != bench:
                continue
            folder = Path(job['folder'])
            v = ({t: r['score'] for t, r in outcomes(folder).items()}
                 if bench == 'automation' else scores(folder, 'skills'))
            values[job['variant']] = v
            specs[job['variant']] = job
        tasks = protocol['development'][bench]['tasks']
        if not all(set(tasks).issubset(v) for v in values.values()):
            development[bench] = dict(status='incomplete_no_confirmation', completed={k:len(v) for k,v in values.items()})
            continue
        means = {k: statistics.mean(v[t] for t in tasks) for k,v in values.items()}
        winner = max(protocol['variants'][bench], key=lambda k: means[k])
        qualified = means[winner] > max(means['base'], means['current'])
        development[bench] = dict(means=means, candidate=winner,
                                  status='frozen_for_confirmation' if qualified else 'no_improvement_no_confirmation')
        if not qualified:
            continue
        winning = Path(specs[winner]['folder'])
        original = Path(read(winning / 'job.json')['refinement_full_template'])
        full_tasks = read(original / 'job.json')['tasks']
        for index, seed in enumerate(protocol['confirmation_seeds'][bench]):
            row = clone(winning, f'{bench}_{winner}_confirm_s{seed}_round614',
                        seed, (9750 if bench == 'automation' else 9760) + index,
                        tasks=full_tasks)
            row.update(stage='confirmation', domain=bench, variant=winner)
            confirmation.append(row)
    (D / 'development_results.json').write_text(json.dumps(dict(at=time.time(),benchmarks=development), indent=2))
    if confirmation:
        target = D / 'confirmation'
        target.mkdir(exist_ok=True)
        if not (target / 'pool').exists():
            (target / 'pool').symlink_to(D / 'pool', target_is_directory=True)
        (target / 'registration.json').write_text(json.dumps(dict(jobs=confirmation), indent=2))
        queue.D = target
        queue.main()


if __name__ == '__main__':
    main()
