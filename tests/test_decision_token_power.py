from random import Random
from types import SimpleNamespace

import pytest

from power_agent.decision_token_power import DecisionTokenPower
from power_agent.artifact_mcmc_power import ArtifactMCMCPower
from power_agent.factorial_artifact_mcmc_power import ExactPolicyState, PartialPolicyTurn
from scripts.run_tb21_v73_decision_token_power import build_config


@pytest.mark.parametrize('temperature', [.5, .8])
def test_runtime_config_retains_original_power_mh(tmp_path, monkeypatch, temperature):
    monkeypatch.setenv('OPENAI_API_KEY', 'test-only-no-network')
    config = build_config(temperature)
    a = config.agents[0]
    agent = DecisionTokenPower(logs_dir=tmp_path, model_name=a.model_name, **a.kwargs)
    assert agent._fixed_alpha == 2.
    assert agent._proposal_temperature == agent._incumbent_temperature == temperature
    assert agent._mcmc_steps == 8
    assert agent._llm.max_tokens == 80000
    assert agent._final_candidate_selection is False
    assert agent.REVIEW_ENABLED is False
    assert agent._decode_ledger.remaining() is None
    assert agent._exact_stop_search_on_terminal is False
    assert len(config.agents) == config.n_attempts == 1
    assert len(config.datasets[0].task_names) == 16


def test_live_cut_draw_and_reverse_evaluation_use_identical_law():
    agent = object.__new__(DecisionTokenPower)
    agent._decision_cut_masses = (.02, .28, .4, .3)
    agent._decision_cut_windows = (2, 4, 8)
    agent._decision_surprise_window = 8
    agent._decision_boundary_limit = 4
    agent._rng = Random(73)
    events = []
    agent._event = lambda name, **data: events.append((name, data))
    state = ExactPolicyState([], [SimpleNamespace(image='restorable')],
                             PartialPolicyTurn('prompt', list(range(8)),
                             [-.1, -.1, -2., -.1, -.1, -4., -.1, -.1],
                             [-.2] * 8, 73))
    cuts = agent._restorable_token_cuts(state)
    for _ in range(100):
        cut, probability = agent._draw_state_cut(state, cuts)
        assert probability == agent._state_cut_probability(state, cut, cuts)
    assert all(event[0] == 'decision_token_cut_draw' for event in events)
    assert any(event[1]['is_action_boundary'] for event in events)


def test_command_revision_metric_distinguishes_extensions_from_rewrites(monkeypatch):
    def retain(self, turns, checkpoints, index):
        self._retained = SimpleNamespace(turns=list(turns))
    monkeypatch.setattr(ArtifactMCMCPower, '_retain', retain)
    agent = object.__new__(DecisionTokenPower)
    events = []
    agent._event = lambda name, **data: events.append((name, data))
    def turn(command):
        return SimpleNamespace(commands=[SimpleNamespace(keystrokes=command)])
    agent._retain([turn('inspect')], [], 0)
    agent._retain([turn('inspect'), turn('solve')], [], 0)
    assert not events
    agent._retain([turn('inspect'), turn('solve differently')], [], 1)
    assert events[-1][1]['first_changed_turn'] == 1
    agent._retain([turn('inspect')], [], 0)
    assert len(events) == 2
