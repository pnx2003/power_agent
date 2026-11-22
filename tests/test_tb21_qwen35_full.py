import asyncio
import json
import os
from pathlib import Path

from harbor.llms.lite_llm import LiteLLM

from scripts.run_tb21_qwen35_full import (
    BASE_INPUT_TOKENS,
    BASE_SUMMARIZATION_THRESHOLD,
    MAX_OUTPUT_TOKENS,
    MODEL_ID,
    SERVER_CONTEXT_TOKENS,
    _full_task_names,
    _load_credentials,
    _scored_task_names,
    build_base_config,
    build_power_config,
    run,
)


def test_base_registers_actual_server_context_limit():
    config = build_base_config()
    model_info = config.agents[0].kwargs["model_info"]
    llm = LiteLLM(model_name=f"openai/{MODEL_ID}", model_info=model_info)

    assert len(config.datasets[0].task_names) == 89
    assert llm.get_model_context_limit() == BASE_INPUT_TOKENS == 100_000
    assert llm.get_model_output_limit() == MAX_OUTPUT_TOKENS == 80_000
    assert BASE_INPUT_TOKENS + MAX_OUTPUT_TOKENS < SERVER_CONTEXT_TOKENS
    assert config.agents[0].kwargs["proactive_summarization_threshold"] == BASE_SUMMARIZATION_THRESHOLD == 40_000
    assert config.environment.kwargs["force_api_mcp"] is True


def test_refill_preserves_scored_trials(tmp_path: Path):
    scored_name = _full_task_names()[0]
    reward = tmp_path / f"{scored_name}__trial-id" / "verifier" / "reward.txt"
    reward.parent.mkdir(parents=True)
    reward.write_text("0.0\n")

    assert _scored_task_names(tmp_path) == {scored_name}


def test_power_uses_server_context_limit():
    config = build_power_config()
    assert config.agents[0].kwargs["llm_kwargs"]["max_input_tokens"] == SERVER_CONTEXT_TOKENS
    assert config.agents[0].kwargs["llm_kwargs"]["max_tokens"] == MAX_OUTPUT_TOKENS
    assert config.environment.kwargs["force_api_mcp"] is True


def test_credentials_are_loaded_without_overwriting_existing_values(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text("AGENTBAY_API_KEY=agentbay-test\nOPENAI_API_KEY=openai-test\n")
    monkeypatch.delenv("AGENTBAY_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "existing")

    _load_credentials(env_file)

    assert os.environ["AGENTBAY_API_KEY"] == "agentbay-test"
    assert os.environ["OPENAI_API_KEY"] == "existing"


def test_plan_excludes_separately_running_task(capsys):
    asyncio.run(run("power", True, exclude_task_names=["feal-linear-cryptanalysis"]))
    assert json.loads(capsys.readouterr().out)["planned_tasks"] == 88


def test_plan_records_local_global_cut_kernel(capsys):
    asyncio.run(run('power', True, exact_cut_window=4096,
                    exact_global_cut_probability=0.1))
    setting = json.loads(capsys.readouterr().out)['sampling']
    assert setting['exact_cut_window'] == 4096
    assert setting['exact_global_cut_probability'] == 0.1
    assert setting['block_size'] == 1024
    assert setting['mcmc_steps'] == 4
