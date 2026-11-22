"""Rerun TB2.1 tasks with documented external-environment failures."""
import argparse
import asyncio
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from harbor.environments.factory import EnvironmentFactory
from harbor.job import Job
from harbor.models.job.config import JobConfig
from scripts.run_tb21_v63_kernel_pilot import build_config, install_unlimited_agent_timeout


TASKS = [
    'mteb-retrieve',
    'mteb-leaderboard',
    'train-fasttext',
    'write-compressor',
    'torch-pipeline-parallelism',
    'feal-differential-cryptanalysis',
    'path-tracing',
    'protein-assembly',
    'schemelike-metacircular-eval',
    'video-processing',
]


def make_config():
    raw = build_config('uniform').model_dump(mode='json')
    raw.update(job_name='exact-token-v66-environment-retry-remote147-mirror-20260926',
               n_concurrent_trials=4, n_attempts=1, tasks=[])
    raw['datasets'][0]['task_names'] = TASKS
    raw['agents'][0].update(name='v66-environment-retry', n_concurrent=4,
                            concurrency_group='v66-environment-retry')
    environment = raw['environment']['kwargs']
    environment.pop('registry_mirror', None)
    environment['registry_mirrors'] = [
        'https://docker.1panel.live',
        'https://docker.m.daocloud.io',
    ]
    return JobConfig.model_validate(raw)


async def run(plan_only):
    install_unlimited_agent_timeout()
    config = make_config()
    print(json.dumps({'job': config.job_name, 'tasks': TASKS,
                      'concurrency': config.n_concurrent_trials,
                      'api_base': config.agents[0].kwargs['api_base'],
                      'hf_endpoint': config.environment.kwargs['hf_endpoint'],
                      'agent_timeout_sec': None}), flush=True)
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
