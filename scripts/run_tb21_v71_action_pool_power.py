"""v71: frozen-context action pools, bounded rank weights, optional public evidence."""

import argparse
import asyncio
import json
from pathlib import Path

from harbor.job import Job
from harbor.models.job.config import JobConfig
from scripts.run_tb21_v68_budgeted_token_mh import build_config as build_v68


BASE = Path('/cpfs01/pnx/terminal-bench-2-1/jobs/tb-2-1-qwen-full2/config.json')
PILOT_TASKS = ['bn-fit-modify', 'filter-js-from-html', 'financial-document-processor',
               'portfolio-optimization', 'polyglot-c-py', 'sqlite-db-truncate',
               'custom-memory-heap-crash', 'query-optimize']


def build_config(arm='power', tasks=None, concurrency=8,
                 api_base='http://109.22.128.145:18600/v1', job_name=None):
    if arm not in ('power', 'evidence'):
        raise ValueError('Unknown arm')
    raw = json.loads(BASE.read_text())
    raw.update(job_name=job_name or f'tb21-v71-action-pool-{arm}-pilot-20261004',
               jobs_dir='/cpfs01/pnx/power_agent/jobs', n_attempts=1,
               n_concurrent_trials=concurrency, tasks=[])
    raw['datasets'][0]['task_names'] = list(tasks or PILOT_TASKS)
    raw['retry']['max_retries'] = 0
    # Reuse the established package mirror and AgentBay setup fixes. The
    # online agent itself uses ordinary Terminus tools, without branches.
    raw['environment'] = build_v68('credit').model_dump(mode='json')['environment']
    raw['environment']['kwargs']['manual_release'] = False
    agent = raw['agents'][0]
    agent.update(name=f'v71-action-pool-{arm}',
                 import_path='power_agent.action_pool_power:ActionPoolPower',
                 n_concurrent=concurrency, concurrency_group=f'v71-{arm}',
                 override_timeout_sec=14400, max_timeout_sec=None)
    agent['kwargs'] = dict(
        api_base=api_base, temperature=1., record_terminal_session=False,
        pool_size=3, rank_beta=1., public_evidence=arm == 'evidence',
        proposal_token_multiplier=3., proposal_token_limit=65536,
        proposal_budget_fraction=.2, candidate_timeout_sec=150,
        critic_max_tokens=2048, sampling_seed=20261071,
        sampling_budget_sec=13800, sampling_boundary_reserve_sec=120,
        llm_kwargs=dict(max_tokens=16384, request_timeout_sec=300,
                        tokenizer_path='/cpfs01/pnx/models/Qwen/Qwen3.6-35B-A3B'))
    return JobConfig.model_validate(raw)


async def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--arm', choices=['power', 'evidence'], default='power')
    p.add_argument('--api-base', default='http://109.22.128.145:18600/v1')
    p.add_argument('--tasks', nargs='+')
    p.add_argument('--full', action='store_true')
    p.add_argument('--exclude-tasks', nargs='*', default=[])
    p.add_argument('--concurrency', type=int, default=8)
    p.add_argument('--job-name')
    p.add_argument('--config-plan')
    p.add_argument('--run', action='store_true')
    args = p.parse_args()
    tasks = json.loads(BASE.read_text())['datasets'][0]['task_names'] if args.full else args.tasks
    if args.exclude_tasks:
        tasks = [t for t in tasks if t not in set(args.exclude_tasks)]
    config = (JobConfig.model_validate_json(Path(args.config_plan).read_text())
              if args.config_plan else build_config(args.arm, tasks, args.concurrency,
                                                   args.api_base, args.job_name))
    print(json.dumps(config.model_dump(mode='json'), indent=2), flush=True)
    if args.run:
        job = await Job.create(config)
        await job.run()


if __name__ == '__main__':
    asyncio.run(main())
