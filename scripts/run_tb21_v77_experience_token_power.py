"""Compiled training experience + original token-cut MH, two probability-target arms."""

import argparse
import asyncio
import json
from pathlib import Path

from harbor.job import Job
from harbor.models.job.config import JobConfig
from scripts.run_tb21_v75_cost_aware_token_power import build_config as build_v75


INDEX = 'data/terminal_training_trajectories_20261005/compiled_experiences_v77_20261005.json'
PILOT = ['bn-fit-modify', 'compile-compcert', 'financial-document-processor',
         'portfolio-optimization', 'rstan-to-pystan', 'pytorch-model-recovery',
         'fix-git', 'build-pmars']


def build_config(beta=1.5, tasks=None, concurrency=8,
                 api_base='http://109.22.128.145:18600/v1', job_name=None):
    tasks = tasks or sorted(p.parent.name for p in
                            Path('/cpfs01/pnx/terminal-bench-2-1/tasks').glob('*/instruction.md'))
    raw = build_v75(1., tasks, concurrency, api_base).model_dump(mode='json')
    raw['job_name'] = job_name or f'tb21-v77-experience-token-a15-b{beta:g}-T1-full89-20261005'
    agent = raw['agents'][0]
    agent.update(name=f'v77-experience-token-b{beta:g}',
        import_path='power_agent.experience_token_power:ExperienceTokenPower',
        concurrency_group=f'v77-experience-token-b{beta:g}')
    agent['kwargs'].update(fixed_alpha=1.5, mcmc_steps=2, sampling_seed=20261077,
        experience_index_path=INDEX, experience_beta=beta, experience_max_chars=5000,
        proposal_token_multiplier=3., proposal_token_limit=240000)
    return JobConfig.model_validate(raw)


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--beta', type=float, default=1.5)
    parser.add_argument('--api-base', default='http://109.22.128.145:18600/v1')
    parser.add_argument('--concurrency', type=int, default=8)
    parser.add_argument('--tasks', nargs='+')
    parser.add_argument('--job-name')
    parser.add_argument('--config-plan')
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    config = (JobConfig.model_validate_json(Path(args.config_plan).read_text())
              if args.config_plan else build_config(args.beta, args.tasks, args.concurrency,
                                                    args.api_base, args.job_name))
    print(json.dumps(dict(job_name=config.job_name, tasks=config.datasets[0].task_names,
                         concurrency=config.n_concurrent_trials,
                         alpha=1.5, beta=config.agents[0].kwargs['experience_beta'],
                         launched=args.run)), flush=True)
    if args.run:
        job = await Job.create(config)
        await job.run()


if __name__ == '__main__':
    asyncio.run(main())
