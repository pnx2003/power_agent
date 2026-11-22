import json

import pytest

from power_agent.temperature_token_power import TemperatureTokenPower
from scripts.audit_power_mh_math import matrix_report
from scripts.queue_token_temperature_sweep import finished_full_job, optional_stage_fits
from scripts.run_tb21_v68_budgeted_token_mh import build_config


@pytest.mark.parametrize('temperature', [1., .8, .7])
def test_general_proposal_temperature_preserves_alpha_two_target(temperature):
    report = matrix_report(2, .1, scale_by_length=True, proposal_temperature=temperature)
    assert report['detailed_balance_max_error'] < 1e-14
    assert report['stationarity_tv'] < 1e-14


@pytest.mark.parametrize('temperature', [1., .8, .7])
@pytest.mark.parametrize('arm', ['scaled', 'credit'])
def test_temperature_config_keeps_target_and_arm_budget(tmp_path, monkeypatch, temperature, arm):
    monkeypatch.setenv('OPENAI_API_KEY', 'test-only-no-network')
    cfg = build_config(arm, concurrency=8, temperature=temperature)
    a = cfg.agents[0]
    agent = TemperatureTokenPower(logs_dir=tmp_path, model_name=a.model_name, **a.kwargs)
    assert agent._fixed_alpha == 2
    assert agent._proposal_temperature == temperature
    assert agent._incumbent_temperature == temperature
    assert agent._mcmc_steps == 4
    assert agent._decode_ledger.proposal_multiplier == (3 if arm == 'credit' else None)


def test_queue_does_not_advance_from_cancelled_or_unfinished_job(tmp_path):
    result = dict(finished_at='2026-10-02', n_total_trials=89,
                  stats=dict(n_completed_trials=89, n_cancelled_trials=0,
                             n_pending_trials=0, n_running_trials=0))
    path = tmp_path / 'result.json'
    path.write_text(json.dumps(result))
    assert finished_full_job(tmp_path)
    result['stats']['n_cancelled_trials'] = 1
    path.write_text(json.dumps(result))
    assert not finished_full_job(tmp_path)
    result['stats'].update(n_cancelled_trials=0, n_completed_trials=5, n_pending_trials=84)
    path.write_text(json.dumps(result))
    assert not finished_full_job(tmp_path)


def test_optional_temperature_requires_room_for_observed_runtime():
    assert optional_stage_fits(24 * 3600, 16 * 3600)
    assert not optional_stage_fits(8 * 3600, 16 * 3600)
