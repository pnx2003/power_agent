import pytest
from pathlib import Path

from power_agent.efficient_experience_power import EfficientExperiencePower
from power_agent.executable_token_power import ExecutableTokenPower
from scripts.run_tb21_v80_efficiency import ARMS, ROOT, build_config
from scripts import run_tb21_v80_efficiency as scheduler


@pytest.mark.parametrize('arm', ARMS)
def test_controls_keep_equal_total_caps_and_reduce_only_search_cost(tmp_path, monkeypatch, arm):
    monkeypatch.setenv('OPENAI_API_KEY', 'offline-test')
    memory = ROOT/'artifacts/v79_sampling_source_20261007/compiled_training_experience.json'
    config = build_config(arm, memory)
    spec = config.agents[0]
    agent = EfficientExperiencePower(logs_dir=tmp_path, model_name=spec.model_name, **spec.kwargs)
    assert config.n_concurrent_trials == spec.n_concurrent == 1
    assert spec.override_timeout_sec == 7200
    assert agent.returned_budget.limit == 65536 and agent._max_episodes == 80
    assert agent._mcmc_steps == (1 if arm == 'mh' else 0)
    assert agent._decode_ledger.proposal_multiplier == .25
    assert agent._decode_ledger.proposal_token_limit == 8192
    assert agent._proposal_budget_fraction == .1 and agent._proposal_timeout_sec == 90
    assert agent._public_reviews == agent.public_review_limit == 0
    assert agent._experience_beta == (.5 if arm == 'mh' else 1.)
    assert agent._exact_stop_search_on_terminal
    assert agent._state_cut_probability.__func__ is ExecutableTokenPower._state_cut_probability
    assert agent._llm.sampling_compute == {}


def test_handoff_waits_for_captured_current_trial_result(tmp_path):
    current = tmp_path/'current'
    current.mkdir()
    worker = dict(current_trials=[str(current)])
    assert not scheduler.drain_ready(worker)
    (current/'result.json').write_text('{}')
    assert scheduler.drain_ready(worker)


def test_old_and_new_workers_share_the_same_host_capacity(monkeypatch):
    monkeypatch.setattr(scheduler, 'alive', lambda pid: pid in (1, 2, 3))
    manifest = dict(cells=[dict(host=145, pid=3), dict(host=152, pid=None)],
                    old_workers=[dict(host=145, pid=1), dict(host=152, pid=2)])
    assert scheduler.host_active_count(manifest, 145) == 2
    assert scheduler.host_active_count(manifest, 152) == 1


def test_two_host_task_partitions_keep_all_three_controls_on_the_same_host(monkeypatch, tmp_path):
    monkeypatch.setattr(scheduler, 'ROOT', tmp_path)
    monkeypatch.setattr(scheduler, 'SOURCE', tmp_path/'source')
    monkeypatch.setattr(scheduler, 'MANIFEST', tmp_path/'manifest.json')
    (tmp_path/'artifacts').mkdir()
    (tmp_path/'source/scripts').mkdir(parents=True)
    initial = dict(cells=[dict(host=145, job=str(tmp_path/'absent'), pid=None)], status='prepared')
    monkeypatch.setattr(scheduler, 'prepare', lambda: initial)
    manifest = scheduler.prepare_two_hosts()
    assert manifest['total_trials'] == 24 and len(manifest['cells']) == 6
    for host in (145, 152):
        cells = [c for c in manifest['cells'] if c['host'] == host]
        assert {c['arm'] for c in cells} == set(ARMS)
        assert all(c['tasks'] == cells[0]['tasks'] for c in cells)
        assert len(cells[0]['tasks']) == 4
    assert set(t for c in manifest['cells'] for t in c['tasks']) == set(scheduler.TASKS)
