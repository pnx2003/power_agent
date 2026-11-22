from scripts.run_tb21_v38_paper_exact_512_full import build_config


def test_v38_strictly_reproduces_official_kernel_per_agent_turn():
    config = build_config()
    agent = config.agents[0]
    llm = agent.kwargs["llm_kwargs"]

    assert len(config.datasets[0].task_names) == 89
    assert config.n_concurrent_trials == agent.n_concurrent == 12
    assert llm["power_alpha"] == 2.0
    assert llm["power_proposal_temperature"] == 0.5
    assert llm["power_max_tokens"] == 16 * 512
    assert llm["power_block_count"] == 16
    assert llm["power_mcmc_steps"] == 10
    assert llm["power_paper_exact"] is True
    assert llm["power_strict_official_reproduction"] is True
    assert llm["power_sglang_dual_logprobs"] is True
    assert llm["power_require_complete_actions"] is False
    assert llm["serialize_actions"] is False
    assert llm["canonicalize_sampled_actions"] is False
    assert "power_turn_budget_sec" not in llm
