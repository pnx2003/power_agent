"""Retry the v66 image-pull failure with two Docker registry mirrors."""
import argparse
import asyncio
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from harbor.environments.factory import EnvironmentFactory
from harbor.job import Job
from harbor.models.job.config import JobConfig

from scripts.run_tb21_v63_kernel_pilot import install_unlimited_agent_timeout
from scripts.run_tb21_v66_environment_retry import make_config


def build_retry_config():
    raw = make_config().model_dump(mode='json')
    raw['job_name'] = 'exact-token-v67-mteb-retrieve-image-retry-remote147-20260926'
    raw['datasets'][0]['task_names'] = ['mteb-retrieve']
    raw['n_concurrent_trials'] = 1
    raw['agents'][0].update(name='v67-image-retry', n_concurrent=1,
                            concurrency_group='v67-image-retry')
    return JobConfig.model_validate(raw)


async def run(plan_only):
    install_unlimited_agent_timeout()
    config = build_retry_config()
    print(json.dumps({
        'job': config.job_name,
        'tasks': config.datasets[0].task_names,
        'registry_mirrors': config.environment.kwargs['registry_mirrors'],
        'api_base': config.agents[0].kwargs['api_base'],
    }), flush=True)
    if plan_only:
        return
    EnvironmentFactory.run_preflight(type=config.environment.type,
                                     import_path=config.environment.import_path)
    job = await Job.create(config)
    await job.run()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan-only', action='store_true')
    asyncio.run(run(parser.parse_args().plan_only))
