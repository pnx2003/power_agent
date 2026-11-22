"""Run a full TB2.1 base or power-MH arm against local Qwen3.5."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
from urllib.request import ProxyHandler, build_opener

from dotenv import dotenv_values
from harbor.environments.factory import EnvironmentFactory
from harbor.job import Job
from harbor.models.job.config import JobConfig

from scripts.run_tb21_v62_1024_unbounded_full import build_config as build_power_v62
from scripts.probe_qwen35_dual_logprobs import probe as probe_dual_logprobs


ROOT = Path(__file__).resolve().parents[1]
BENCHMARK_ROOT = Path("/cpfs01/pnx/terminal-bench-2-1")
FULL2_CONFIG = BENCHMARK_ROOT / "jobs/tb-2-1-qwen-full2/config.json"
MODEL_PATH = "/cpfs01/models/Qwen/Qwen3.5-35B-A3B"
MODEL_ID = "Qwen/Qwen3.5-35B-A3B"
API_BASE = "http://127.0.0.1:8000/v1"
CONCURRENCY = 4
AGENT_TIMEOUT_SEC = 172_800
SERVER_CONTEXT_TOKENS = 262_144
MAX_OUTPUT_TOKENS = 80_000
# Leave room for tokenizer-estimation error and the next model response.
# Harbor estimates Qwen's prompt length with a generic tokenizer. Keep enough
# server context in reserve for an 80k response even when that estimate is low.
BASE_INPUT_TOKENS = 100_000
BASE_SUMMARIZATION_THRESHOLD = 40_000
SESSION_LOCK = "/tmp/agentbay-session-create-qwen35-full.lock"


def _full_task_names() -> list[str]:
    config = json.loads(FULL2_CONFIG.read_text(encoding="utf-8"))
    names = list(config["datasets"][0]["task_names"])
    if len(names) != 89 or len(set(names)) != 89:
        raise RuntimeError(f"Expected 89 unique full2 tasks, found {len(names)}")
    return names


def _set_shared_environment(raw: dict) -> None:
    kwargs = raw["environment"].setdefault("kwargs", {})
    kwargs.update(
        manual_release=True,
        force_api_mcp=True,
        package_setup_timeout_sec=1800,
        session_create_serialize=True,
        session_create_min_interval_sec=2,
        session_create_lock_path=SESSION_LOCK,
        session_create_failure_cooldown_sec=90,
        session_create_max_attempts=120,
        session_create_retry_base_sec=10,
        session_create_retry_max_sec=120,
    )


def build_base_config(attempts: int = 1) -> JobConfig:
    raw = json.loads(FULL2_CONFIG.read_text(encoding="utf-8"))
    raw.update(
        job_name="tb21-qwen35-base-full-20260926-r1",
        n_concurrent_trials=CONCURRENCY,
        tasks=[],
        n_attempts=attempts,
    )
    raw["datasets"][0]["task_names"] = _full_task_names()
    agent = raw["agents"][0]
    agent.update(
        model_name=f"openai/{MODEL_ID}",
        n_concurrent=CONCURRENCY,
        concurrency_group="qwen35-base-full-r1",
        override_timeout_sec=AGENT_TIMEOUT_SEC,
    )
    agent["kwargs"]["proactive_summarization_threshold"] = BASE_SUMMARIZATION_THRESHOLD
    agent["kwargs"]["api_base"] = API_BASE
    agent["kwargs"]["model_info"] = {
        "max_input_tokens": BASE_INPUT_TOKENS,
        "max_output_tokens": MAX_OUTPUT_TOKENS,
        "input_cost_per_token": 0,
        "output_cost_per_token": 0,
    }
    agent["kwargs"].setdefault("llm_kwargs", {})["max_tokens"] = MAX_OUTPUT_TOKENS
    _set_shared_environment(raw)
    return JobConfig.model_validate(raw)


def build_power_config(attempts: int = 1) -> JobConfig:
    raw = build_power_v62().model_dump(mode="json")
    raw.update(
        job_name="tb21-qwen35-power-mh4-1024-unbounded-full-20260926-r1",
        n_concurrent_trials=CONCURRENCY,
        tasks=[],
        n_attempts=attempts,
    )
    raw["datasets"][0]["task_names"] = _full_task_names()
    agent = raw["agents"][0]
    agent.update(
        model_name=f"openai/{MODEL_ID}",
        n_concurrent=CONCURRENCY,
        concurrency_group="qwen35-power-full-r1",
        override_timeout_sec=AGENT_TIMEOUT_SEC,
    )
    agent["kwargs"]["api_base"] = API_BASE
    agent["kwargs"].setdefault("llm_kwargs", {})["tokenizer_path"] = MODEL_PATH
    agent["kwargs"]["llm_kwargs"]["max_tokens"] = MAX_OUTPUT_TOKENS
    agent["kwargs"]["llm_kwargs"]["max_input_tokens"] = SERVER_CONTEXT_TOKENS
    _set_shared_environment(raw)
    return JobConfig.model_validate(raw)


def _verify_endpoint(api_base: str = API_BASE) -> None:
    opener = build_opener(ProxyHandler({}))
    with opener.open(api_base.rstrip('/') + "/models", timeout=10) as response:
        models = json.load(response).get("data", [])
    if MODEL_ID not in {item.get("id") for item in models}:
        raise RuntimeError(f"Local endpoint does not serve {MODEL_ID}")


def _scored_task_names(job_dir: Path) -> set[str]:
    if not job_dir.is_dir():
        raise ValueError(f"Scored-results directory does not exist: {job_dir}")
    return {
        reward.parent.parent.name.split("__", 1)[0]
        for reward in job_dir.glob("*/verifier/reward.txt")
    }


def _load_credentials(env_file: Path) -> None:
    values = dotenv_values(env_file)
    for name in ("AGENTBAY_API_KEY", "OPENAI_API_KEY"):
        if not os.environ.get(name):
            value = values.get(name)
            if not value:
                raise RuntimeError(f"{name} is missing from {env_file}")
            os.environ[name] = value


async def run(arm: str, plan_only: bool, api_base: str = API_BASE,
              job_name: str | None = None, transition_cache_size: int = 8,
              native_dual_logprobs: bool = False, concurrency: int = CONCURRENCY,
              resume_scored_from: Path | None = None,
              task_names: list[str] | None = None,
              exclude_task_names: list[str] | None = None,
              allow_eol_bullseye: bool = False,
              pull_timeout_sec: int | None = None,
              exact_cut_window: int = 0,
              exact_global_cut_probability: float = 1.0,
              attempts: int = 1) -> None:
    if transition_cache_size < 0:
        raise ValueError('transition_cache_size must be nonnegative')
    if concurrency < 1:
        raise ValueError('concurrency must be positive')
    if exact_cut_window < 0 or not 0 < exact_global_cut_probability <= 1:
        raise ValueError('cut window must be nonnegative and global probability in (0, 1]')
    if arm != 'power' and (exact_cut_window or exact_global_cut_probability != 1.0):
        raise ValueError('MH cut configuration is only available for the power arm')
    if pull_timeout_sec is not None and pull_timeout_sec < 60:
        raise ValueError('pull_timeout_sec must be at least 60')
    if attempts < 1:
        raise ValueError('attempts must be positive')
    config = build_base_config(attempts) if arm == "base" else build_power_config(attempts)
    if job_name is not None:
        config.job_name = job_name
        config.agents[0].concurrency_group = job_name
    config.n_concurrent_trials = concurrency
    config.agents[0].n_concurrent = concurrency
    config.agents[0].kwargs['api_base'] = api_base
    if task_names is not None:
        requested = set(task_names)
        unknown = requested - set(config.datasets[0].task_names)
        if unknown:
            raise ValueError(f"Unknown tasks: {sorted(unknown)}")
        config.datasets[0].task_names = [
            name for name in config.datasets[0].task_names if name in requested
        ]
    if exclude_task_names:
        excluded = set(exclude_task_names)
        unknown = excluded - set(_full_task_names())
        if unknown:
            raise ValueError(f"Unknown excluded tasks: {sorted(unknown)}")
        config.datasets[0].task_names = [
            name for name in config.datasets[0].task_names if name not in excluded
        ]
    if allow_eol_bullseye:
        config.environment.kwargs['allow_eol_bullseye'] = True
    if pull_timeout_sec is not None:
        config.environment.kwargs['pull_timeout_sec'] = pull_timeout_sec
    if arm == 'power':
        config.agents[0].kwargs['transition_cache_size'] = transition_cache_size
        config.agents[0].kwargs['exact_cut_window'] = exact_cut_window
        config.agents[0].kwargs['exact_global_cut_probability'] = exact_global_cut_probability
        if native_dual_logprobs:
            config.agents[0].kwargs['llm_kwargs']['native_generated_token_query'] = True
    if resume_scored_from is not None:
        scored = _scored_task_names(resume_scored_from)
        config.datasets[0].task_names = [
            name for name in config.datasets[0].task_names if name not in scored
        ]
    task_names = config.datasets[0].task_names
    if not task_names or len(task_names) > 89:
        raise RuntimeError(f"Expected 1-89 configured tasks, found {len(task_names)}")
    details = {
        "arm": arm,
        "job": config.job_name,
        "model": MODEL_ID,
        "endpoint": api_base,
        "planned_tasks": len(task_names),
        "concurrency": config.n_concurrent_trials,
        "timeout_sec": config.agents[0].override_timeout_sec,
        "environment_image": config.environment.kwargs.get("image_id"),
        "task_count": len(task_names),
        "resume_scored_from": str(resume_scored_from) if resume_scored_from else None,
        "allow_eol_bullseye": config.environment.kwargs.get('allow_eol_bullseye', False),
        "pull_timeout_sec": config.environment.kwargs.get('pull_timeout_sec'),
    }
    if arm == "base":
        details["model_info"] = config.agents[0].kwargs["model_info"]
    if arm == "power":
        kwargs = config.agents[0].kwargs
        details["sampling"] = {
            "block_size": kwargs["block_size"],
            "block_count": kwargs["block_num"],
            "mcmc_steps": kwargs["mcmc_steps"],
            "alpha": kwargs["fixed_alpha"],
            "proposal_temperature": kwargs["proposal_temperature"],
            "sampling_budget_sec": kwargs["sampling_budget_sec"],
            "max_tokens_per_turn": kwargs["llm_kwargs"]["max_tokens"],
            "transition_cache_size": kwargs["transition_cache_size"],
            "native_dual_logprobs": kwargs["llm_kwargs"]["native_generated_token_query"],
            "exact_cut_window": kwargs["exact_cut_window"],
            "exact_global_cut_probability": kwargs["exact_global_cut_probability"],
        }
    print(json.dumps(details, indent=2), flush=True)
    if plan_only:
        return
    _verify_endpoint(api_base)
    if arm == 'power' and native_dual_logprobs:
        result = probe_dual_logprobs(
            api_base.removesuffix('/v1').rstrip('/'),
            max_rescore_difference=None,
        )
        print(json.dumps({'dual_logprob_probe': result}), flush=True)
    EnvironmentFactory.run_preflight(
        type=config.environment.type,
        import_path=config.environment.import_path,
    )
    job = await Job.create(config)
    expected_trials = len(task_names) * attempts
    if len(job) != expected_trials:
        raise RuntimeError(f"Expected {expected_trials} resolved trials ({len(task_names)} tasks x {attempts} attempts), got {len(job)}")
    await job.run()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("base", "power"), required=True)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--api-base", default=API_BASE)
    parser.add_argument("--job-name")
    parser.add_argument("--transition-cache-size", type=int, default=8)
    parser.add_argument("--exact-cut-window", type=int, default=0)
    parser.add_argument("--exact-global-cut-probability", type=float, default=1.0)
    parser.add_argument("--native-dual-logprobs", action="store_true")
    parser.add_argument("--concurrency", type=int, default=CONCURRENCY)
    parser.add_argument("--resume-scored-from", type=Path)
    parser.add_argument("--task-names", nargs="+")
    parser.add_argument("--exclude-task-names", nargs="+")
    parser.add_argument("--allow-eol-bullseye", action="store_true")
    parser.add_argument("--pull-timeout-sec", type=int)
    parser.add_argument("--attempts", type=int, default=1)
    parser.add_argument("--credential-source-pid", "--agentbay-key-source-pid",
                        type=int)
    parser.add_argument("--credential-env-file", type=Path)
    args = parser.parse_args()
    if args.credential_env_file is not None:
        _load_credentials(args.credential_env_file)
    if args.credential_source_pid is not None:
        entries = Path(f'/proc/{args.credential_source_pid}/environ').read_bytes().split(b'\0')
        source = dict(entry.split(b'=', 1) for entry in entries if b'=' in entry)
        for name in ('AGENTBAY_API_KEY', 'OPENAI_API_KEY'):
            if not os.environ.get(name):
                value = source.get(name.encode(), b'')
                if not value:
                    raise RuntimeError(f'{name} not found in the specified running process')
                os.environ[name] = value.decode('utf-8')
    asyncio.run(run(args.arm, args.plan_only, args.api_base,
                    args.job_name, args.transition_cache_size,
                    args.native_dual_logprobs, args.concurrency,
                    args.resume_scored_from, args.task_names, args.exclude_task_names,
                    args.allow_eol_bullseye, args.pull_timeout_sec,
                    args.exact_cut_window, args.exact_global_cut_probability,
                    args.attempts))


if __name__ == "__main__":
    main()
