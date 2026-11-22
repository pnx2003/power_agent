"""Prepare a paired six-task pilot; never merge historical successes."""

import json
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TASKS = ['bn-fit-modify', 'caffe-cifar-10', 'llm-inference-batching-scheduler',
         'sanitize-git-repo', 'multi-source-data-merger', 'crack-7z-hash']


def main():
    base = json.loads((ROOT / 'configs/artifact_mcmc_v27_affected_8gpu.json').read_text())
    variants = {'review': dict(recent_cut_probability=0.9, proposal_budget_fraction=0.4),
                'explore': dict(recent_cut_probability=0.5, proposal_budget_fraction=0.25)}
    manifest = dict(created_at=datetime.now(timezone.utc).isoformat(),
                    version='2026.09.14.3', revision='r2', task_count=6, trials_per_task=2,
                    seeds_per_setting=1, task_names=TASKS,
                    interpretation='Paired pilot: review-only versus review plus exploration/budget changes. '
                                   'Not a full-suite estimate; the two exploration changes are not isolated.',
                    jobs={})
    for variant, changes in variants.items():
        config = json.loads(json.dumps(base))
        job = f'artifact-mcmc-power-v28-{variant}-pilot-20260914-r2'
        config['job_name'] = job
        config['n_concurrent_trials'] = 3
        config['datasets'][0]['task_names'] = TASKS
        agent = config['agents'][0]
        agent['import_path'] = 'power_agent.reviewed_artifact_mcmc_power:ReviewedArtifactMCMCPower'
        agent['n_concurrent'] = 3
        agent['kwargs'].update(changes)
        agent['kwargs'].update(sampling_seed=20260914, sampling_boundary_reserve_sec=1200,
            review_timeout_sec=150, review_candidate_limit=3, completion_repair_rounds=2,
            completion_repair_turns=8, completion_repair_budget_sec=1200)
        path = ROOT / f'configs/artifact_mcmc_v28_{variant}_pilot_r2.json'
        with path.open('x') as stream:
            json.dump(config, stream, indent=2)
            stream.write('\n')
        manifest['jobs'][variant] = dict(name=job, config=str(path), **changes)
    path = ROOT / 'configs/artifact_mcmc_v28_pilot_manifest_r2.json'
    with path.open('x') as stream:
        json.dump(manifest, stream, indent=2)
        stream.write('\n')
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
