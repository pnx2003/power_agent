from scripts.run_tb21_v44_exact_token_full import build_config as build_v44
from scripts.run_tb21_v47_mh4_resume_shard import CONCURRENCY, SHARDS, build_config


def test_v47_runs_full_suite_with_four_mh_steps():
    configs = [build_config(index) for index in range(len(SHARDS))]
    tasks = [
        task
        for config in configs
        for task in config.datasets[0].task_names
    ]
    assert tasks == list(build_v44().datasets[0].task_names)
    assert len(tasks) == len(set(tasks)) == 89
    assert [len(config.datasets[0].task_names) for config in configs] == [45, 44]
    for config in configs:
        agent = config.agents[0]
        assert config.n_concurrent_trials == CONCURRENCY == 3
        assert agent.n_concurrent == 3
        assert agent.kwargs["mcmc_steps"] == 4
        assert agent.kwargs["sampling_seed"] == 20260947
        assert agent.kwargs["sampling_budget_sec"] == 13_800
        assert agent.kwargs["defer_mcmc_while_busy"] is True
        assert agent.kwargs["require_restorable_turns"] is False
        assert config.environment.kwargs["package_setup_timeout_sec"] == 1800
