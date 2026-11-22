"""Paired pilot results, retaining errors and missing scores in the denominator."""

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main():
    manifest = json.loads((ROOT / 'configs/artifact_mcmc_v28_pilot_manifest_r2.json').read_text())
    result = {}
    for variant, spec in manifest['jobs'].items():
        job = ROOT / 'jobs' / spec['name']
        rows = []
        for path in sorted(job.glob('*/result.json')):
            data = json.loads(path.read_text())
            if not data.get('finished_at'):
                continue
            meta = ((data.get('agent_result') or {}).get('metadata') or {}).get('cumulative_mcmc_power') or {}
            rows.append(dict(task=path.parent.name.split('__')[0],
                reward=((data.get('verifier_result') or {}).get('rewards') or {}).get('reward'),
                error=(data.get('exception_info') or {}).get('exception_type'),
                sampler_stop=meta.get('sampler_stop_reason'), review=meta.get('completion_review'),
                selection=meta.get('final_candidate_selection'),
                repair_rounds=meta.get('repair_rounds'), review_calls=meta.get('review_calls')))
        result[variant] = dict(job=str(job), total=len(manifest['task_names']),
                               finished=len(rows), passed=sum(x['reward'] == 1 for x in rows), tasks=rows)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
