from scripts.prepare_tb21_v50_valid_rerun import invalid_reason
from scripts.run_tb21_v50_invalid_rerun_shard import CONCURRENCY, build_config, rerun_tasks


def test_sampler_error_invalidates_scored_trial():
    result = {
        "exception_info": None,
        "verifier_result": {"rewards": {"reward": 1}},
        "agent_result": {"metadata": {"cumulative_mcmc_power": {
            "sampler_error": {"exception_type": "RuntimeError", "message": "failed"}
        }}},
    }
    assert invalid_reason(result)["kind"] == "sampler_error"


def test_v50_rerun_uses_shared_serial_session_gate():
    tasks = rerun_tasks()
    assert len(tasks) == 14
    for shard in range(2):
        config = build_config(shard)
        environment = config.environment.kwargs
        assert config.n_concurrent_trials == CONCURRENCY == 16
        assert environment["session_create_serialize"] is True
        assert environment["session_create_min_interval_sec"] == 2
        assert environment["session_create_lock_path"] == "/tmp/agentbay-session-create-v50.lock"
        assert config.agents[0].kwargs["mcmc_steps"] == 2


def test_merge_sources_cover_both_rerun_jobs():
    from scripts.merge_tb21_v50_reruns import SOURCES

    assert {path.name for path in SOURCES} == {
        "exact-token-trajectory-v50-invalid-rerun-local-20260921",
        "exact-token-trajectory-v50-invalid-rerun-remote-147-20260921",
    }
