"""Run a focused validation of raw-evidence candidate adjudication."""

import asyncio
import copy
import json
from pathlib import Path

from harbor.environments.factory import EnvironmentFactory
from harbor.models.job.config import JobConfig

from scripts.run_tb21_v29_job import ExplicitSourceJob


ROOT = Path(__file__).resolve().parents[1]
JOB = 'artifact-mcmc-power-v30-adjudication-20260915'
TASKS = ['bn-fit-modify', 'polyglot-c-py', 'count-dataset-tokens']
SEEDS = [20260917, 20260918, 20260919]


def build_config():
    source = json.loads((ROOT/'configs/artifact_mcmc_v29_factorial_8gpu.json').read_text())
    template = next(agent for agent in source['agents'] if agent['name'] == 'v29-mcmc_review')
    source.update(job_name=JOB, n_concurrent_trials=3, datasets=[], n_attempts=1,
                  tasks=[dict(path=f'/cpfs01/pnx/terminal-bench-2-1/tasks/{task}', source='tasks')
                         for task in TASKS], agents=[])
    for seed in SEEDS:
        agent = copy.deepcopy(template)
        agent.update(name=f'v30-mcmc-adjudicated-s{seed}',
            import_path=('power_agent.factorial_artifact_mcmc_power:'
                         'TrajectoryMCMCAdjudicated'),
            n_concurrent=3, concurrency_group='v30-adjudication')
        agent['kwargs'].update(sampling_seed=seed, sampling_budget_sec=10800,
                               sampling_boundary_reserve_sec=2400,
                               review_timeout_sec=300,
                               completion_repair_budget_sec=2400)
        agent['override_timeout_sec'] = 11400
        source['agents'].append(agent)
    return JobConfig.model_validate(source)


async def run():
    config = build_config()
    EnvironmentFactory.run_preflight(type=config.environment.type,
                                     import_path=config.environment.import_path)
    job = await ExplicitSourceJob.create(config)
    print(json.dumps(dict(job=JOB, tasks=TASKS, seeds=SEEDS, planned_trials=len(job),
                          concurrent_trials=config.n_concurrent_trials,
                          version='2026.09.15.2')), flush=True)
    await job.run()


if __name__ == '__main__':
    asyncio.run(run())
