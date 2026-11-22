"""v69 diagnostic ablation: cheaper token MH, with optional public review."""

import argparse
import asyncio
import json

from harbor.job import Job
from scripts.run_tb21_v68_budgeted_token_mh import build_config as build_v68


TASKS = ['polyglot-c-py', 'sqlite-db-truncate', 'bn-fit-modify', 'filter-js-from-html']


def build_config(arm='lean', tasks=None, concurrency=4, api_base='http://109.22.128.141:18600/v1'):
    raw = build_v68('credit', tasks or TASKS, api_base, concurrency).model_dump(mode='json')
    raw['job_name'] = f'tb21-v69-token-mh-{arm}-pilot-20261002'
    agent = raw['agents'][0]
    agent.update(name=f'v69-token-mh-{arm}',
                 import_path='power_agent.budgeted_agent_token_power:BudgetedAgentTokenPower',
                 concurrency_group=f'v69-{arm}')
    agent['kwargs'].update(
        sampling_seed=20261069, block_size=8192, mcmc_steps=1,
        exact_cut_window=8192, exact_boundary_cut_probability=.5,
        fixed_alpha=1.25, temperature=.8, proposal_temperature=.8, incumbent_temperature=.8,
        proposal_token_multiplier=.5, proposal_token_limit=32768,
        proposal_timeout_sec=180, proposal_budget_fraction=.25,
        sampling_boundary_reserve_sec=1200,
        exact_stop_search_on_terminal=True, exact_continue_after_proposal_timeout=True,
        exact_repetition_tail_tokens=256, exact_reject_capped_proposals=True,
        public_completion_review=arm == 'review', completion_repair_rounds=1,
        completion_repair_turns=6, completion_repair_budget_sec=900,
    )
    agent['kwargs']['llm_kwargs'].update(max_tokens=16384)
    from harbor.models.job.config import JobConfig
    return JobConfig.model_validate(raw)


async def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--arm', choices=['lean', 'review'], default='lean')
    p.add_argument('--tasks', nargs='+')
    p.add_argument('--concurrency', type=int, default=4)
    p.add_argument('--api-base', default='http://109.22.128.141:18600/v1')
    p.add_argument('--job-name')
    p.add_argument('--run', action='store_true')
    args = p.parse_args()
    config = build_config(args.arm, args.tasks, args.concurrency, args.api_base)
    if args.job_name:
        config.job_name = args.job_name
    print(json.dumps(config.model_dump(mode='json'), indent=2), flush=True)
    if args.run:
        job = await Job.create(config)
        await job.run()


if __name__ == '__main__':
    asyncio.run(main())
