from scripts.run_tb21_v51_mh4_full_shard import (
    CONCURRENCY,
    MODEL_CONTEXT_TOKENS,
    PER_TURN_MAX_TOKENS,
    SESSION_CREATE_LOCK,
    all_tasks,
    build_config,
    shard_tasks,
)


def test_v51_covers_all_tasks_once():
    tasks = shard_tasks(0) + shard_tasks(1)
    assert len(all_tasks()) == 89
    assert len(tasks) == len(set(tasks)) == 89
    assert tasks == all_tasks()


def test_v51_uses_mh4_and_shared_agentbay_gate():
    for shard in range(2):
        config = build_config(shard)
        environment = config.environment.kwargs
        agent = config.agents[0]
        assert config.n_concurrent_trials == CONCURRENCY == 16
        assert agent.kwargs["mcmc_steps"] == 4
        assert agent.kwargs["proposal_budget_fraction"] is None
        assert agent.kwargs["defer_mcmc_while_busy"] is True
        assert agent.kwargs["llm_kwargs"]["max_tokens"] == PER_TURN_MAX_TOKENS == 131_072
        assert agent.kwargs["llm_kwargs"]["max_input_tokens"] == MODEL_CONTEXT_TOKENS == 262_144
        assert environment["session_create_serialize"] is True
        assert environment["session_create_lock_path"] == SESSION_CREATE_LOCK
        assert environment["session_create_failure_cooldown_sec"] == 90


def test_remote_disables_native_generated_token_query():
    remote = build_config(1)
    assert remote.agents[0].kwargs["llm_kwargs"]["native_generated_token_query"] is False
