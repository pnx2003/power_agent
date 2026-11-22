from scripts.run_tb21_v35_per_decode_power_pilot import TASKS
from scripts.run_tb21_v36_single_stage_power_pilot import build_config


def test_v36_uses_one_terminal_constrained_power_stage_per_turn():
    config = build_config()
    agent = config.agents[0]
    llm = agent.kwargs["llm_kwargs"]

    assert len(TASKS) == len(set(TASKS)) == 5
    assert config.n_concurrent_trials == agent.n_concurrent == 5
    assert llm["power_alpha"] == 2.0
    assert llm["power_proposal_temperature"] == 0.5
    assert llm["power_max_tokens"] == 80_000
    assert llm["power_block_count"] == 1
    assert llm["power_mcmc_steps"] == 10
    assert llm["power_paper_exact"] is False
    assert llm["power_require_complete_actions"] is True
    assert llm["power_sglang_dual_logprobs"] is True
