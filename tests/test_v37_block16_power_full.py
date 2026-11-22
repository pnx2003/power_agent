from scripts.run_tb21_v37_block16_power_full import build_config


def test_v37_runs_all_tasks_with_sixteen_power_blocks():
    config = build_config()
    agent = config.agents[0]
    llm = agent.kwargs["llm_kwargs"]

    assert len(config.datasets[0].task_names) == 89
    assert config.n_concurrent_trials == agent.n_concurrent == 12
    assert llm["power_alpha"] == 2.0
    assert llm["power_proposal_temperature"] == 0.5
    assert llm["power_max_tokens"] == 80_000
    assert llm["power_block_count"] == 16
    assert llm["power_max_tokens"] // llm["power_block_count"] == 5_000
    assert llm["power_mcmc_steps"] == 10
    assert llm["power_paper_exact"] is False
    assert llm["power_require_complete_actions"] is True
