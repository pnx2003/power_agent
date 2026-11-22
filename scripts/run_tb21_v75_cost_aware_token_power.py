"""Fixed alpha=2 token MH; compare proposal T=.5/.8 with the same cost-aware cuts."""

import argparse
import asyncio
import json
from pathlib import Path

from harbor.job import Job
from harbor.models.job.config import JobConfig
from scripts.run_tb21_v74_executable_token_power import build_config as build_v74
from scripts.run_tb21_v73_decision_token_power import pilot_tasks


def build_config(temperature=.5, tasks=None, concurrency=8,
                 api_base='http://109.22.128.145:18600/v1', job_name=None):
    raw = build_v74(2., temperature, tasks, concurrency, api_base).model_dump(mode='json')
    raw['job_name'] = job_name or f'tb21-v75-cost-aware-token-a2-T{temperature:g}-pilot16-20261004'
    agent = raw['agents'][0]
    agent.update(name=f'v75-cost-aware-token-a2-T{temperature:g}',
        import_path='power_agent.cost_aware_token_power:CostAwareTokenPower',
        concurrency_group=f'v75-cost-aware-token-a2-T{temperature:g}')
    agent['kwargs'].update(sampling_seed=20261075,
        cost_cut_local_window=2048, cost_cut_execution_scale=4096,
        cost_cut_write_scale=8192, cost_cut_failure_scale=8192)
    raw['environment']['import_path']='power_agent.mirror_fallback_environment:MirrorFallbackAgentBayEnvironment'
    # Stop genuinely stalled pulls, then use the second route within the same
    # 6000-second outer environment-start allowance. Task images stay identical.
    raw['environment']['kwargs'].update(pull_stall_timeout_sec=600, pull_timeout_sec=4800)
    return JobConfig.model_validate(raw)


async def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--temperature',type=float,default=.5)
    parser.add_argument('--api-base',default='http://109.22.128.145:18600/v1')
    parser.add_argument('--concurrency',type=int,default=8)
    parser.add_argument('--tasks',nargs='+')
    parser.add_argument('--job-name')
    parser.add_argument('--config-plan')
    parser.add_argument('--run',action='store_true')
    args=parser.parse_args()
    config=(JobConfig.model_validate_json(Path(args.config_plan).read_text())
        if args.config_plan else build_config(args.temperature,args.tasks,args.concurrency,args.api_base,args.job_name))
    print(json.dumps(config.model_dump(mode='json'),indent=2),flush=True)
    if args.run:
        job=await Job.create(config)
        await job.run()


if __name__=='__main__':
    asyncio.run(main())
