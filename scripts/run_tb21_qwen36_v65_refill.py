"""Complete the Qwen3.6 v65 uniform-cut experiment using separate base rescoring."""

import argparse
import asyncio
import json
import math
import os
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener

from harbor.environments.factory import EnvironmentFactory
from harbor.job import Job
from harbor.models.job.config import JobConfig

from scripts.consolidate_qwen35_tb21 import valid_result
from scripts.merge_tb21_qwen36_v65 import DEST, NEW
from scripts.run_tb21_qwen35_full import _load_credentials
from scripts.run_tb21_v63_kernel_pilot import install_unlimited_agent_timeout

ENDPOINT = 'http://109.22.128.162:18600/v1'
JOB_NAME = 'exact-token-v65-uniform-remote162-refill-20260929'
MODEL_ID = 'Qwen/Qwen3.6-35B-A3B'
FULL2 = Path('/cpfs01/pnx/terminal-bench-2-1/jobs/tb-2-1-qwen-full2')


def build_config(merged=DEST, endpoint=ENDPOINT, concurrency=6):
    if not 1 <= concurrency <= 12:
        raise ValueError('Concurrency must be between 1 and 12 for this endpoint')
    raw = json.loads((NEW / 'config.json').read_text())
    all_tasks = json.loads((FULL2 / 'config.json').read_text())['datasets'][0]['task_names']
    if len(all_tasks) != 89 or len(set(all_tasks)) != 89:
        raise RuntimeError('Expected 89 unique full2 tasks')
    scored = {checked[0] for f in merged.glob('*/result.json')
              if (checked := valid_result(f)) is not None}
    if not scored:
        raise RuntimeError('No verified scored trials in merged directory; merge first')
    remaining = [task for task in all_tasks if task not in scored]
    if not remaining:
        raise RuntimeError('All tasks already scored')
    raw.update(job_name=JOB_NAME, tasks=[], n_attempts=1, n_concurrent_trials=concurrency)
    raw['datasets'][0]['task_names'] = remaining
    agent = raw['agents'][0]
    agent.update(n_concurrent=concurrency, concurrency_group=JOB_NAME)
    agent['kwargs']['api_base'] = endpoint
    agent['kwargs']['transition_cache_size'] = 8
    agent['kwargs']['llm_kwargs'].update(
        native_generated_token_query=False, max_input_tokens=262144,
        request_timeout_sec=1800,
    )
    raw['environment']['kwargs'].update(
        session_create_serialize=True, session_create_min_interval_sec=2,
        session_create_lock_path='/tmp/agentbay-session-create-qwen35-full.lock',
        manual_release=True, allow_eol_bullseye=True,
    )
    return JobConfig.model_validate(raw)


def probe_rescore(endpoint, temperature=0.5):
    """Exercise exactly the stock generate + T=1 rescore path (no native sentinel)."""
    opener = build_opener(ProxyHandler({}))
    root = endpoint.removesuffix('/v1').rstrip('/')

    def request(path, payload=None):
        req = Request(root + path,
                      data=None if payload is None else json.dumps(payload).encode(),
                      headers={'Content-Type': 'application/json'})
        with opener.open(req, timeout=120) as response:
            return json.load(response)

    models = request('/v1/models')['data']
    if MODEL_ID not in {model['id'] for model in models}:
        raise RuntimeError('Endpoint does not serve the expected Qwen3.6 model')
    prefix = request('/tokenize', {'prompt': '<|im_start|>user\nCompute 17+28.\n'
                                  '<|im_end|>\n<|im_start|>assistant\n<think>\n'})['tokens']
    generated = request('/generate', {
        'input_ids': prefix, 'sampling_params': {
            'max_new_tokens': 16, 'temperature': temperature, 'top_p': 1.0, 'top_k': -1},
        'return_logprob': True, 'return_text_in_logprobs': False,
        'logprob_start_len': len(prefix) - 1,
    })
    ids = generated['output_ids']
    q = generated['meta_info'].get('output_token_logprobs') or []
    scored = request('/generate', {
        'input_ids': prefix + ids,
        'sampling_params': {'max_new_tokens': 0, 'temperature': 1.0},
        'return_logprob': True, 'return_text_in_logprobs': False,
        'logprob_start_len': len(prefix) - 1,
    })
    p = (scored['meta_info'].get('input_token_logprobs') or [])[1:]
    if not ids or len(q) != len(ids) or len(p) != len(ids):
        raise RuntimeError('Missing or misaligned proposal/base logprobs')
    for token, qr, pr in zip(ids, q, p, strict=True):
        if qr[1] != token or pr[1] != token or not all(math.isfinite(r[0]) for r in (qr, pr)):
            raise RuntimeError('Invalid proposal/base token probabilities')
    t1_error = max(abs(qr[0] - pr[0]) for qr, pr in zip(q, p, strict=True))
    return dict(model=MODEL_ID, generated_tokens=len(ids), temperature=temperature,
                t1_proposal_base_max_error=t1_error if temperature == 1 else None,
                base_rescore_aligned=True, native_dual_logprobs=False)


async def run(args):
    config = build_config(endpoint=args.api_base, concurrency=args.concurrency)
    k = config.agents[0].kwargs
    print(json.dumps(dict(job=config.job_name, endpoint=args.api_base,
        tasks=config.datasets[0].task_names, concurrency=config.n_concurrent_trials,
        sampling={key:k[key] for key in ('block_size','block_num','mcmc_steps',
                  'fixed_alpha','proposal_temperature','exact_cut_window',
                  'exact_global_cut_probability','sampling_budget_sec')},
        native_dual_logprobs=False, base_logprob_source='separate_T1_rescore',
        resume_scored_from=str(DEST)), indent=2), flush=True)
    if args.plan_only:
        return
    print(json.dumps({'endpoint_probe': probe_rescore(args.api_base)}), flush=True)
    install_unlimited_agent_timeout()
    EnvironmentFactory.run_preflight(type=config.environment.type,
                                     import_path=config.environment.import_path)
    job = await Job.create(config)
    if len(job) != len(config.datasets[0].task_names):
        raise RuntimeError('Resolved task count differs from refill plan')
    await job.run()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--api-base', default=ENDPOINT)
    parser.add_argument('--concurrency', type=int, default=6)
    parser.add_argument('--credential-env-file', type=Path)
    parser.add_argument('--plan-only', action='store_true')
    args = parser.parse_args()
    for key in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','all_proxy','ALL_PROXY'):
        os.environ.pop(key, None)
    if args.credential_env_file:
        _load_credentials(args.credential_env_file)
    asyncio.run(run(args))
