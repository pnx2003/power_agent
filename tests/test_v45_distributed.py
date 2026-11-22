from scripts.run_tb21_v44_exact_token_full import build_config as build_v44
from scripts.run_tb21_v45_distributed_shard import SHARDS, build_config


def test_v45_shards_partition_all_tasks_once():
    expected = list(build_v44().datasets[0].task_names)
    configs = [build_config(index) for index in range(len(SHARDS))]
    actual = [
        task
        for config in configs
        for task in config.datasets[0].task_names
    ]
    assert actual == expected
    assert len(actual) == len(set(actual)) == 89
    assert [len(config.datasets[0].task_names) for config in configs] == [15, 15, 30, 29]


def test_v45_shards_use_declared_endpoints_and_full_mh_budget():
    for index, (tag, endpoint, concurrency) in enumerate(SHARDS):
        config = build_config(index)
        agent = config.agents[0]
        assert config.n_concurrent_trials == concurrency
        assert agent.n_concurrent == concurrency
        assert agent.kwargs["api_base"] == endpoint
        assert agent.kwargs["mcmc_steps"] == 2
        assert agent.kwargs["proposal_budget_fraction"] is None
        assert agent.kwargs["sampling_seed"] == 20260945
        native_query = agent.kwargs["llm_kwargs"].get(
            "native_generated_token_query", True
        )
        assert native_query is (not tag.startswith("remote-"))
