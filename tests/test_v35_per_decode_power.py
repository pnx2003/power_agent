from scripts.run_tb21_v35_per_decode_power_pilot import TASKS, build_config


def test_v35_runs_power_mh_inside_each_complete_agent_decode():
    config = build_config()
    agent = config.agents[0]
    kwargs = agent.kwargs
    llm = kwargs["llm_kwargs"]

    assert len(TASKS) == len(set(TASKS)) == 5
    assert config.n_concurrent_trials == agent.n_concurrent == 5
    assert agent.import_path.endswith(":StepwisePowerTerminus")
    assert kwargs["max_turns"] == 1_000_000
    assert llm["power_alpha"] == 4.0
    assert llm["power_proposal_temperature"] == 0.25
    assert llm["power_max_tokens"] == 80_000
    assert llm["power_block_count"] == 16
    assert llm["power_max_tokens"] // llm["power_block_count"] == 5_000
    assert llm["power_mcmc_steps"] == 10
    assert llm["power_paper_exact"] is True
    assert llm["power_sglang_dual_logprobs"] is True
    assert llm["canonicalize_sampled_actions"] is True
