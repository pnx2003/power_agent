import pytest

from scripts.run_tb21_v39_paper_exact_alpha_full import alpha_tag, build_config


@pytest.mark.parametrize("alpha", [1.5, 3.0, 4.0])
def test_v39_sweeps_only_alpha_and_its_coupled_proposal_temperature(alpha):
    config = build_config(alpha)
    agent = config.agents[0]
    llm = agent.kwargs["llm_kwargs"]

    assert config.job_name == (
        f"paper-exact-512-v39-alpha{alpha_tag(alpha)}-full-4gpu-20260918"
    )
    assert len(config.datasets[0].task_names) == 89
    assert config.n_concurrent_trials == agent.n_concurrent == 12
    assert llm["power_alpha"] == alpha
    assert llm["power_proposal_temperature"] == pytest.approx(1.0 / alpha)
    assert llm["power_max_tokens"] == 16 * 512
    assert llm["power_block_count"] == 16
    assert llm["power_mcmc_steps"] == 10
    assert llm["power_seed"] == 20260927
    assert llm["power_paper_exact"] is True
    assert llm["power_strict_official_reproduction"] is True
    assert llm["power_require_complete_actions"] is False
    assert llm["serialize_actions"] is False
    assert llm["canonicalize_sampled_actions"] is False


@pytest.mark.parametrize("alpha", [0.0, 0.5, float("inf")])
def test_v39_rejects_invalid_alpha(alpha):
    with pytest.raises(ValueError):
        build_config(alpha)
