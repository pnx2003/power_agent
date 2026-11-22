"""Report only matched SkillsBench rewards, with every phase kept separate."""
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.queue_skills_tuning_round416 import RUN, read, write


def main():
    registration = read(RUN / 'registration.json')
    comparisons = []
    for role, lane in registration['roles'].items():
        for block in lane['blocks'] + read(RUN/role/'reserve_blocks.json').get('blocks', []):
            arms = []
            for policy in block['policies']:
                folder = RUN / role / block['name'] / 'jobs' / f'skillsbench_{policy}_s{block["seed"]}'
                values = {r['task']: r['reward'] for r in read(folder / 'manifest.json').get('rows', [])
                          if r.get('valid') and r['task'] in block['tasks']}
                arms.append(values)
            common = sorted(arms[0].keys() & arms[1].keys())
            means = [sum(a[t] for t in common) / len(common) for a in arms] if common else [None, None]
            comparisons.append(dict(role=role, phase=block['name'], seed=block['seed'],
                policies=block['policies'], valid=[len(a) for a in arms], planned=len(block['tasks']),
                paired=len(common), paired_means=means,
                delta=means[1] - means[0] if common else None,
                wins=sum(arms[1][t] > arms[0][t] for t in common),
                ties=sum(arms[1][t] == arms[0][t] for t in common),
                losses=sum(arms[1][t] < arms[0][t] for t in common)))
    snapshot = dict(at=time.time(), main_source_policy=registration['main_source_policy'],
        note='Both arms are new variants with the same tasks and seed. Old main controls were retired; their saved partial results remain separate. Historical Base comparisons require explicit common-task and seed caveats.',
        comparisons=comparisons)
    write(RUN / 'paired_results.json', snapshot)
    for row in comparisons:
        print(json.dumps(row, ensure_ascii=False))


if __name__ == '__main__':
    main()
