"""Runnable training-memory ablation on the existing token MH implementation."""

import argparse
import asyncio
import json
from pathlib import Path

from harbor.job import Job
from harbor.models.job.config import JobConfig
from scripts.run_tb21_v75_cost_aware_token_power import build_config as build_v75


INDEX = 'data/terminal_training_trajectories_20261005/reference_index.json'


def build_config(temperature=.8, tasks=None, concurrency=8,
                 api_base='http://109.22.128.152:18600/v1', job_name=None,
                 mcmc_steps=2, use_memory=True, reference_index=INDEX):
    tasks = tasks or sorted(p.parent.name for p in
                            Path('/cpfs01/pnx/terminal-bench-2-1/tasks').glob('*/instruction.md'))
    raw = build_v75(temperature, tasks, concurrency, api_base).model_dump(mode='json')
    arm = 'memory' if use_memory else 'control'
    raw['job_name'] = job_name or f'tb21-v76-training-{arm}-token-a2-T{temperature:g}-N{mcmc_steps}'
    agent = raw['agents'][0]
    agent.update(name=f'v76-training-{arm}-token-power',
                 concurrency_group=f'v76-training-{arm}-token-power')
    agent['kwargs'].update(mcmc_steps=mcmc_steps, sampling_seed=20261076)
    if use_memory:
        agent['import_path'] = 'power_agent.training_reference_token_power:TrainingReferenceTokenPower'
        agent['kwargs'].update(reference_index_path=reference_index,
                               reference_mode='cross_task', reference_max_chars=4096)
    return JobConfig.model_validate(raw)


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--temperature', type=float, default=.8)
    parser.add_argument('--api-base', default='http://109.22.128.152:18600/v1')
    parser.add_argument('--concurrency', type=int, default=8)
    parser.add_argument('--mcmc-steps', type=int, default=2)
    parser.add_argument('--tasks', nargs='+')
    parser.add_argument('--job-name')
    parser.add_argument('--reference-index', default=INDEX)
    parser.add_argument('--no-memory', action='store_true')
    parser.add_argument('--save-config')
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    config = build_config(args.temperature, args.tasks, args.concurrency, args.api_base,
                          args.job_name, args.mcmc_steps, not args.no_memory, args.reference_index)
    if args.save_config:
        Path(args.save_config).write_text(config.model_dump_json(indent=2)+'\n')
    print(json.dumps(dict(job_name=config.job_name, import_path=config.agents[0].import_path,
                          memory=not args.no_memory, mcmc_steps=args.mcmc_steps,
                          launched=args.run)), flush=True)
    if args.run:
        job = await Job.create(config)
        await job.run()


if __name__ == '__main__':
    asyncio.run(main())
