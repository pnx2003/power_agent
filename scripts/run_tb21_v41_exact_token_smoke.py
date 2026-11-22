"""One-task end-to-end gate for exact token-cut Agent trajectory MCMC."""

import asyncio
import json

from harbor.environments.factory import EnvironmentFactory
from harbor.job import Job
from harbor.models.job.config import JobConfig

from scripts.run_tb21_v40_whole_trajectory_power_pilot import build_config as build_v40


JOB = 'exact-token-trajectory-v41-smoke-20260920-r2'
TASK = 'count-dataset-tokens'


def build_config() -> JobConfig:
    raw = build_v40().model_dump(mode='json')
    raw.update(job_name=JOB, n_concurrent_trials=1, tasks=[], n_attempts=1)
    raw['datasets'][0]['task_names'] = [TASK]
    agent = raw['agents'][0]
    agent.update(
        name='v41-exact-token-trajectory-smoke',
        n_concurrent=1,
        concurrency_group='v41-exact-token-smoke-gpu47',
        override_timeout_sec=4_200,
    )
    agent['kwargs'].update(
        api_base='http://127.0.0.1:18600/v1',
        block_size=512,
        block_num=32,
        mcmc_steps=2,
        sampling_seed=20260941,
        sampling_budget_sec=3_900,
        sampling_boundary_reserve_sec=300,
        proposal_timeout_sec=180,
        proposal_budget_fraction=0.75,
        require_restorable_turns=True,
        restorable_poll_interval_sec=5,
        restorable_turn_timeout_sec=1_800,
    )
    agent['kwargs']['llm_kwargs'].update(
        max_tokens=80_000,
        request_timeout_sec=1_200,
    )
    return JobConfig.model_validate(raw)


async def run() -> None:
    config = build_config()
    EnvironmentFactory.run_preflight(
        type=config.environment.type, import_path=config.environment.import_path
    )
    job = await Job.create(config)
    print(json.dumps({
        'job': JOB,
        'task': TASK,
        'planned_trials': len(job),
        'api_base': 'http://127.0.0.1:18600/v1',
        'policy_token_block': 512,
        'block_count': 32,
        'policy_token_budget': 16_384,
        'mcmc_steps_per_block': 2,
        'cut': 'uniform exact policy-token position',
        'snapshot_contract': 'quiescent checkpoint before every Agent turn',
    }), flush=True)
    if len(job) != 1:
        raise RuntimeError(f'Expected one trial, resolved {len(job)}')
    await job.run()


if __name__ == '__main__':
    asyncio.run(run())
