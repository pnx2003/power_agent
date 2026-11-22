"""Original token MH, with decision-aware cuts; no complete-trajectory TTS."""

import argparse
import asyncio
import json
from pathlib import Path
import random

from harbor.job import Job
from harbor.models.job.config import JobConfig
from scripts.run_tb21_v68_budgeted_token_mh import build_config as build_v68


BASE = Path('/cpfs01/pnx/terminal-bench-2-1/jobs/tb-2-1-qwen-full2/config.json')
DIAGNOSTIC_TASKS = ['bn-fit-modify', 'filter-js-from-html',
                    'financial-document-processor', 'portfolio-optimization',
                    'polyglot-c-py', 'sqlite-db-truncate',
                    'custom-memory-heap-crash', 'query-optimize']


def pilot_tasks():
    all_tasks = json.loads(BASE.read_text())['datasets'][0]['task_names']
    extra = random.Random(20261072).sample(sorted(set(all_tasks) - set(DIAGNOSTIC_TASKS)), 8)
    return DIAGNOSTIC_TASKS + extra


def build_config(temperature=.5, tasks=None, concurrency=8,
                 api_base='http://109.22.128.145:18600/v1', job_name=None):
    raw = build_v68('scaled', tasks or pilot_tasks(), api_base, concurrency,
                    temperature).model_dump(mode='json')
    raw['job_name'] = job_name or f'tb21-v73-decision-token-T{temperature:g}-pilot16-20261004'
    agent = raw['agents'][0]
    agent.update(name=f'v73-decision-token-T{temperature:g}',
                 import_path='power_agent.decision_token_power:DecisionTokenPower',
                 concurrency_group=f'v73-decision-token-T{temperature:g}',
                 override_timeout_sec=22500)
    agent['kwargs'].update(
        sampling_seed=20261073, fixed_alpha=2., block_size=2048, mcmc_steps=8,
        sampling_budget_sec=21600, sampling_boundary_reserve_sec=900,
        proposal_token_multiplier=None, proposal_token_limit=None,
        # These old proposal-law controls are superseded by the subclass.
        exact_cut_window=0, exact_global_cut_probability=1.,
        exact_scale_global_by_length=False, exact_boundary_cut_probability=0.,
        decision_cut_masses=[.02, .28, .4, .3],
        decision_cut_windows=[2048, 8192, 32768],
        decision_surprise_window=8192, decision_boundary_limit=4,
        # Keep full original replies and the unmodified terminal MH rule.
        exact_stop_search_on_terminal=False, exact_repetition_tail_tokens=0,
        exact_reject_capped_proposals=False,
        final_candidate_selection=False, completion_repair_rounds=0,
    )
    raw['environment']['kwargs'].update(manual_release=False, shared_vm=False)
    return JobConfig.model_validate(raw)


async def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--temperature', type=float, default=.5)
    p.add_argument('--api-base', default='http://109.22.128.145:18600/v1')
    p.add_argument('--concurrency', type=int, default=8)
    p.add_argument('--tasks', nargs='+')
    p.add_argument('--job-name')
    p.add_argument('--config-plan')
    p.add_argument('--run', action='store_true')
    args = p.parse_args()
    config = (JobConfig.model_validate_json(Path(args.config_plan).read_text())
              if args.config_plan else build_config(args.temperature, args.tasks,
              args.concurrency, args.api_base, args.job_name))
    print(json.dumps(config.model_dump(mode='json'), indent=2), flush=True)
    if args.run:
        job = await Job.create(config)
        await job.run()


if __name__ == '__main__':
    asyncio.run(main())
