"""Opt-in v65 token-MH cost ablations. Default prints configs; --run executes.

These preserve token continuation and whole accepted environments. Credit caps
decode search relative to incumbent generation, not GPU cost or IID pass@4.
"""

import argparse
import asyncio
import json
import math

from harbor.job import Job
from scripts.run_tb21_v63_kernel_pilot import build_config as build_v65


def build_config(arm='credit', tasks=None, api_base=None, concurrency=2, temperature=None):
    raw = build_v65('uniform').model_dump(mode='json')
    raw.update(job_name=f'tb21-v68-token-mh-{arm}-20260930', n_concurrent_trials=concurrency)
    if tasks:
        raw['datasets'][0]['task_names'] = tasks
    agent = raw['agents'][0]
    agent.update(name=f'v68-token-mh-{arm}', n_concurrent=concurrency,
                 concurrency_group=f'v68-{arm}', override_timeout_sec=14400)
    k = agent['kwargs']
    if api_base:
        k['api_base'] = api_base
    k.update(sampling_seed=20260968, sampling_budget_sec=13800,
             sampling_boundary_reserve_sec=600, exact_cut_window=2048,
             exact_global_cut_probability=.1,
             exact_scale_global_by_length=True, proposal_token_multiplier=None)
    if arm == 'uniform':
        k.update(exact_cut_window=0, exact_global_cut_probability=1.,
                 exact_scale_global_by_length=False)
    elif arm == 'credit':
        k['proposal_token_multiplier'] = 3.
    elif arm != 'scaled':
        raise ValueError('arm must be uniform, scaled, or credit')
    if temperature is not None:
        if not math.isfinite(temperature) or not 0 < temperature <= 1:
            raise ValueError('temperature must be finite and in (0, 1] for this backend')
        agent.update(import_path='power_agent.temperature_token_power:TemperatureTokenPower',
                     name=f'v70-token-mh-{arm}-T{temperature:g}',
                     concurrency_group=f'v70-{arm}-T{temperature:g}')
        k.update(temperature=temperature, incumbent_temperature=temperature,
                 proposal_temperature=temperature)
    from harbor.models.job.config import JobConfig
    return JobConfig.model_validate(raw)


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm', choices=['uniform', 'scaled', 'credit'], default='credit')
    parser.add_argument('--tasks', nargs='+')
    parser.add_argument('--api-base')
    parser.add_argument('--concurrency', type=int, default=2)
    parser.add_argument('--job-name')
    parser.add_argument('--temperature', type=float,
                        help='Vary proposal/incumbent temperature with alpha fixed at 2 (v70)')
    parser.add_argument('--config-plan', help='Execute an already prepared configuration verbatim')
    parser.add_argument('--full', action='store_true', help='Run all tasks from the full2 task manifest')
    parser.add_argument('--exclude-tasks', nargs='*', default=[])
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    if args.full:
        from pathlib import Path
        manifest = Path('/cpfs01/pnx/terminal-bench-2-1/jobs/tb-2-1-qwen-full2/config.json')
        args.tasks = json.loads(manifest.read_text())['datasets'][0]['task_names']
    if args.exclude_tasks:
        excluded = set(args.exclude_tasks)
        args.tasks = [task for task in args.tasks if task not in excluded]
    if args.config_plan:
        from pathlib import Path
        from harbor.models.job.config import JobConfig
        config = JobConfig.model_validate_json(Path(args.config_plan).read_text())
    else:
        config = build_config(args.arm, args.tasks, args.api_base, args.concurrency, args.temperature)
    if args.job_name:
        config.job_name = args.job_name
    print(json.dumps(config.model_dump(mode='json'), indent=2))
    if args.run:
        job = await Job.create(config)
        await job.run()


if __name__ == '__main__':
    asyncio.run(main())
