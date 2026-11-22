from scripts.run_tb21_v44_exact_token_full import build_config


def test_v44_disables_global_proposal_fraction_cutoff():
    config = build_config()
    kwargs = config.agents[0].kwargs

    assert len(config.datasets[0].task_names) == 89
    assert kwargs["mcmc_steps"] == 2
    assert kwargs["proposal_budget_fraction"] is None
    assert kwargs["sampling_budget_sec"] == 13_800
    assert kwargs["sampling_boundary_reserve_sec"] == 900
