"""Fixed-alpha token MH: execution/write cuts, fresh tool observations."""

import argparse
import asyncio
import json
from pathlib import Path

from harbor.job import Job
from harbor.models.job.config import JobConfig
from scripts.run_tb21_v73_decision_token_power import build_config as build_v73, pilot_tasks


def build_config(alpha=2., temperature=.8, tasks=None, concurrency=8,
                 api_base='http://109.22.128.145:18600/v1', job_name=None):
    if alpha <= 1:
        raise ValueError('this power ablation requires alpha > 1')
    raw = build_v73(temperature, tasks, concurrency, api_base).model_dump(mode='json')
    raw['job_name'] = job_name or f'tb21-v74-executable-token-a{alpha:g}-T{temperature:g}-pilot16-20261004'
    agent = raw['agents'][0]
    agent.update(name=f'v74-executable-token-a{alpha:g}-T{temperature:g}',
                 import_path='power_agent.executable_token_power:ExecutableTokenPower',
                 concurrency_group=f'v74-executable-token-a{alpha:g}-T{temperature:g}')
    kwargs = agent['kwargs']
    for name in ('decision_cut_masses', 'decision_cut_windows', 'decision_surprise_window',
                 'decision_boundary_limit'):
        kwargs.pop(name)
    kwargs.update(fixed_alpha=alpha, sampling_seed=20261074, transition_cache_size=0,
                  executable_cut_windows=[2048, 8192, 32768], executable_surprise_window=8192)
    return JobConfig.model_validate(raw)


async def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--alpha', type=float, default=2.)
    p.add_argument('--temperature', type=float, default=.8)
    p.add_argument('--api-base', default='http://109.22.128.145:18600/v1')
    p.add_argument('--concurrency', type=int, default=8)
    p.add_argument('--tasks', nargs='+')
    p.add_argument('--job-name')
    p.add_argument('--config-plan')
    p.add_argument('--run', action='store_true')
    args = p.parse_args()
    config = (JobConfig.model_validate_json(Path(args.config_plan).read_text())
              if args.config_plan else build_config(args.alpha, args.temperature,
                  args.tasks, args.concurrency, args.api_base, args.job_name))
    print(json.dumps(config.model_dump(mode='json'), indent=2), flush=True)
    if args.run:
        job = await Job.create(config)
        await job.run()


if __name__ == '__main__':
    asyncio.run(main())
