from scripts.run_tb21_v45_remote146_interruption_rerun import (
    AFFECTED_TASKS,
    build_config,
)


def test_remote146_rerun_contains_only_outage_affected_unsuccessful_tasks():
    config = build_config()
    assert config.datasets[0].task_names == AFFECTED_TASKS
    assert len(AFFECTED_TASKS) == len(set(AFFECTED_TASKS)) == 12
    assert "modernize-scientific-stack" not in AFFECTED_TASKS
    assert config.n_concurrent_trials == 12
    agent = config.agents[0]
    assert agent.n_concurrent == 12
    assert agent.kwargs["api_base"] == "http://109.22.128.146:18600/v1"
    assert agent.kwargs["llm_kwargs"]["native_generated_token_query"] is False
