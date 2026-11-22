from scripts.run_tb21_v48_infra_refill_shard import (
    CONCURRENCY,
    SHARDS,
    build_config,
    refill_tasks,
)


def test_v48_partitions_all_remaining_tasks_once():
    configs = [build_config(index) for index in range(len(SHARDS))]
    tasks = [task for config in configs for task in config.datasets[0].task_names]
    assert tasks == refill_tasks()
    assert len(tasks) == len(set(tasks)) == 44
    assert [len(config.datasets[0].task_names) for config in configs] == [22, 22]


def test_v48_limits_cold_starts_and_extends_package_setup_timeout():
    for index, (tag, endpoint, _) in enumerate(SHARDS):
        config = build_config(index)
        agent = config.agents[0]
        assert config.n_concurrent_trials == CONCURRENCY == 3
        assert agent.n_concurrent == 3
        assert config.environment.kwargs["package_setup_timeout_sec"] == 1800
        assert agent.kwargs["api_base"] == endpoint
        assert agent.kwargs["mcmc_steps"] == 2
        assert agent.kwargs["llm_kwargs"].get("native_generated_token_query", True) is True
