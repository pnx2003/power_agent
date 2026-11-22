from scripts.run_tb21_v44_exact_token_full import build_config as build_v44
from scripts.run_tb21_v46_live_resume_shard import (
    AFFECTED_TASKS,
    SHARDS,
    build_config,
)


def test_v46_affected_cohort_is_unique_subset_of_full_suite():
    full = set(build_v44().datasets[0].task_names)
    assert len(AFFECTED_TASKS) == len(set(AFFECTED_TASKS)) == 47
    assert set(AFFECTED_TASKS) <= full


def test_v46_shards_partition_affected_cohort_once():
    configs = [build_config(index) for index in range(len(SHARDS))]
    actual = [
        task
        for config in configs
        for task in config.datasets[0].task_names
    ]
    assert actual == AFFECTED_TASKS
    assert [len(config.datasets[0].task_names) for config in configs] == [12, 11, 12, 12]


def test_v46_uses_live_incumbent_and_remote_rescoring():
    for index, (tag, endpoint, concurrency) in enumerate(SHARDS):
        config = build_config(index)
        agent = config.agents[0]
        assert config.n_concurrent_trials == concurrency
        assert agent.n_concurrent == concurrency
        assert agent.kwargs["api_base"] == endpoint
        assert agent.kwargs["defer_mcmc_while_busy"] is True
        assert agent.kwargs["require_restorable_turns"] is False
        native = agent.kwargs["llm_kwargs"].get("native_generated_token_query", True)
        assert native is (not tag.startswith("remote-"))
