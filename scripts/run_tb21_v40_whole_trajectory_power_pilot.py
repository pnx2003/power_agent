"""Run an exact token-cut whole-Agent-trajectory power-MH pilot."""

import asyncio
import json

from harbor.environments.factory import EnvironmentFactory
from harbor.job import Job
from harbor.models.job.config import JobConfig

from scripts.run_tb21_v32_exact_pilot import build_config as build_v32


JOB = 'whole-trajectory-power-v40-pilot-4gpu-20260919-r1'
TASKS = [
    'bn-fit-modify',
    'caffe-cifar-10',
    'compile-compcert',
    'count-dataset-tokens',
    'polyglot-c-py',
]


def build_config() -> JobConfig:
    raw = build_v32().model_dump(mode='json')
    raw.update(job_name=JOB, n_concurrent_trials=4, tasks=[], n_attempts=1)
    raw['datasets'][0]['task_names'] = TASKS
    agent = raw['agents'][0]
    agent.update(
        name='v40-whole-trajectory-power',
        import_path=(
            'power_agent.factorial_artifact_mcmc_power:'
            'ExactTokenTrajectoryPowerMCMC'
        ),
        n_concurrent=4,
        concurrency_group='v40-whole-trajectory-power-gpu03',
        override_timeout_sec=14_400,
    )
    agent['kwargs'].update(
        temperature=0.5,
        incumbent_temperature=0.5,
        proposal_temperature=0.5,
        fixed_alpha=2,
        token_block_mode=True,
        trajectory_score_mode='token_sum',
        length_normalize_scores=False,
        block_size=2_048,
        block_num=96,
        mcmc_steps=2,
        max_turns=1_000_000,
        sampling_seed=20260940,
        sampling_budget_sec=13_800,
        sampling_boundary_reserve_sec=900,
        defer_mcmc_while_busy=True,
        recent_cut_probability=0,
        recent_cut_limit=4,
        cut_distribution_mode='exact_policy_token',
        repetition_penalty=0,
        final_candidate_selection=False,
        proposal_timeout_sec=900,
        proposal_budget_fraction=0.5,
    )
    agent['kwargs']['llm_kwargs'].update(max_tokens=80_000, request_timeout_sec=3_600)
    return JobConfig.model_validate(raw)


async def run() -> None:
    config = build_config()
    EnvironmentFactory.run_preflight(
        type=config.environment.type, import_path=config.environment.import_path
    )
    job = await Job.create(config)
    print(json.dumps({
        'job': JOB,
        'planned_trials': len(job),
        'gpus': [0, 1, 2, 3],
        'policy_token_block': 2_048,
        'nominal_policy_token_budget': 196_608,
        'single_turn_max_new_tokens': 80_000,
        'mcmc_steps_per_block': 2,
        'alpha': 2,
        'proposal_and_incumbent_temperature': 0.5,
        'cut': 'uniform exact policy-token position with in-turn continuation',
        'tool_results': 'conditioning only; excluded from token count and MH score',
    }), flush=True)
    if len(job) != len(TASKS):
        raise RuntimeError(f'Expected {len(TASKS)} trials, resolved {len(job)}')
    await job.run()


if __name__ == '__main__':
    asyncio.run(run())
