"""Freeze one 48-trial job: six tasks x two seeds x four search/review cells."""

import copy
import json
from datetime import datetime, timezone
from pathlib import Path

from harbor.models.job.config import JobConfig


ROOT = Path(__file__).resolve().parents[1]
JOB = 'artifact-mcmc-power-v29-factorial-8gpu-20260915'
TASKS = ['multi-source-data-merger', 'crack-7z-hash', 'bn-fit-modify',
         'sanitize-git-repo', 'llm-inference-batching-scheduler', 'caffe-cifar-10']
SEEDS = [20260915, 20260916]
CELLS = {'single': ('SingleTrajectory', False, False),
         'single_review': ('SingleTrajectoryReview', False, True),
         'mcmc': ('TrajectoryMCMC', True, False),
         'mcmc_review': ('TrajectoryMCMCReview', True, True)}


def build_config():
    base = json.loads((ROOT/'configs/artifact_mcmc_v28_explore_pilot_r2.json').read_text())
    config = copy.deepcopy(base)
    config.update(job_name=JOB, n_concurrent_trials=8, datasets=[], n_attempts=1,
                  tasks=[dict(path=f'/cpfs01/pnx/terminal-bench-2-1/tasks/{task}', source='tasks')
                         for task in TASKS], agents=[])
    for seed in SEEDS:
        for arm, (cls, search, review) in CELLS.items():
            agent = copy.deepcopy(base['agents'][0])
            agent.update(name='v29-'+arm,
                import_path='power_agent.factorial_artifact_mcmc_power:'+cls,
                n_concurrent=2, concurrency_group='v29-'+arm)
            agent['kwargs'].update(sampling_seed=seed,
                sampling_boundary_reserve_sec=1200 if review else 120,
                final_candidate_selection=review,
                recent_cut_probability=0.5, proposal_budget_fraction=0.25)
            config['agents'].append(agent)
    JobConfig.model_validate(config)
    return config


def main():
    config = build_config()
    manifest = dict(created_at=datetime.now(timezone.utc).isoformat(),
        version='2026.09.15.1', job_name=JOB, task_names=TASKS, seeds=SEEDS,
        task_count=6, trial_count=48, concurrent_trials=8,
        cells={arm: dict(agent_class=cls, search_enabled=search, review_enabled=review)
               for arm, (cls, search, review) in CELLS.items()},
        budget=dict(sampling_seconds=13800, agent_timeout_seconds=14400,
                    review_included_in_sampling_budget=True),
        interpretation='Same scaffold 2x2 ablation; historical full2 is only a directional reference. '
                       'Same caps, with actual tokens and wall time reported separately. '
                       'Six diagnostic tasks and two seeds are not a full-suite estimate.')
    for path, obj in [(ROOT/'configs/artifact_mcmc_v29_factorial_8gpu.json', config),
                      (ROOT/'configs/artifact_mcmc_v29_factorial_manifest.json', manifest)]:
        with path.open('x') as stream:
            json.dump(obj, stream, ensure_ascii=False, indent=2)
            stream.write('\n')
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
