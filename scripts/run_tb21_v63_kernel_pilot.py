"""Small paired TB2.1 diagnostic: four draws, uniform vs corrected local mixture.

Uses remote 147 for inference and AgentBay for tools. No full-benchmark queue.
The v65 restart uses a persistent HF mirror, no Agent deadline, eight trials.
"""

import argparse
import asyncio
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from harbor.environments.factory import EnvironmentFactory
from harbor.job import Job
from harbor.models.job.config import JobConfig
from harbor.trial.trial import Trial
from scripts.run_tb21_v57_mh4_long_cache import build_config as build_v57


TASKS = ['count-dataset-tokens', 'sqlite-db-truncate', 'adaptive-rejection-sampler',
         'financial-document-processor']


def install_unlimited_agent_timeout():
    """Interpret -1 as no Agent deadline in this dedicated runner only.

    Harbor normally treats a None override as falling back to task.toml.
    Keep setup, individual request and verifier timeouts unchanged.
    """
    original = Trial._compute_agent_timeout_sec

    def compute(trial):
        if trial.config.agent.override_timeout_sec == -1:
            return None
        return original(trial)

    Trial._compute_agent_timeout_sec = compute


def build_config(arm):
    raw = build_v57(1).model_dump(mode='json')
    raw.update(job_name=f'exact-token-v65-{arm}-remote147-mirror-20260926',
               n_concurrent_trials=4, tasks=[], n_attempts=1)
    raw['datasets'][0]['task_names'] = TASKS
    raw['retry']['max_retries'] = 0
    agent = raw['agents'][0]
    agent.update(name=f'v65-{arm}-four-draws', n_concurrent=4,
                 concurrency_group='v65-remote147-diagnostic', override_timeout_sec=-1,
                 max_timeout_sec=None)
    agent['kwargs'].update(
        sampling_seed=20260963, block_size=2048, block_num=None, mcmc_steps=4,
        exact_cut_window=8192 if arm == 'mixture' else 0,
        exact_global_cut_probability=.125 if arm == 'mixture' else 1.,
        sampling_budget_sec=None, proposal_timeout_sec=None,
        checkpoint_min_free_gib=20.,
        incumbent_generation_attempts=1, require_restorable_turns=False,
    )
    agent['kwargs']['llm_kwargs'].update(native_generated_token_query=False,
                                       request_timeout_sec=300, max_tokens=80000)
    raw['environment'].setdefault('kwargs', {}).update(manual_release=True,
                                                      hf_endpoint='https://hf-mirror.com',
                                                      package_setup_timeout_sec=1800)
    return JobConfig.model_validate(raw)


async def run(plan_only):
    install_unlimited_agent_timeout()
    configs = [build_config(arm) for arm in ('uniform', 'mixture')]
    for config in configs:
        print(json.dumps(dict(job=config.job_name, tasks=TASKS,
            endpoint=config.agents[0].kwargs['api_base'], concurrency=4,
            agent_timeout_sec=None, total_concurrency=8,
            hf_endpoint=config.environment.kwargs.get('hf_endpoint'),
            configuration=config.agents[0].kwargs,
            interpretation='diagnostic_only; busy defer and filesystem restore remain approximations')),
            flush=True)
    if plan_only:
        return
    EnvironmentFactory.run_preflight(type=configs[0].environment.type,
                                    import_path=configs[0].environment.import_path)
    async def one(config):
        job = await Job.create(config)
        await job.run()
    await asyncio.gather(*(one(config) for config in configs))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan-only', action='store_true')
    asyncio.run(run(parser.parse_args().plan_only))
