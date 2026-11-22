import pytest

from power_agent.factorial_artifact_mcmc_power import ExactTokenTrajectoryPowerMCMC
from scripts.run_tb21_v63_kernel_pilot import build_config, install_unlimited_agent_timeout


@pytest.mark.parametrize('arm', ['uniform', 'mixture'])
def test_pilot_constructs_real_agent_with_single_incumbent_attempt(tmp_path, arm, monkeypatch):
    monkeypatch.setenv('OPENAI_API_KEY', 'test-only-no-network')
    monkeypatch.setenv('LITELLM_LOCAL_MODEL_COST_MAP', 'True')
    config = build_config(arm)
    agent_config = config.agents[0]
    agent = ExactTokenTrajectoryPowerMCMC(
        logs_dir=tmp_path, model_name=agent_config.model_name, **agent_config.kwargs)
    assert agent._incumbent_generation_attempts == 1
    assert agent._propagate_sampling_errors
    assert agent._mcmc_steps == 4
    assert agent._exact_cut_window == (8192 if arm == 'mixture' else 0)
    assert config.n_concurrent_trials == 4
    assert len(config.datasets[0].task_names) == 4
    assert agent_config.override_timeout_sec == -1
    assert config.environment.kwargs['hf_endpoint'] == 'https://hf-mirror.com'


def test_runner_disables_real_harbor_agent_deadline(monkeypatch):
    from types import SimpleNamespace
    from harbor.trial.trial import Trial

    monkeypatch.setattr(Trial, '_compute_agent_timeout_sec', lambda self: 5400)
    install_unlimited_agent_timeout()
    unlimited = SimpleNamespace(config=SimpleNamespace(agent=SimpleNamespace(override_timeout_sec=-1)))
    ordinary = SimpleNamespace(config=SimpleNamespace(agent=SimpleNamespace(override_timeout_sec=None)))
    assert Trial._compute_agent_timeout_sec(unlimited) is None
    assert Trial._compute_agent_timeout_sec(ordinary) == 5400
