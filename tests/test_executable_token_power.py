import itertools
import math
from random import Random
from types import SimpleNamespace

import pytest
from harbor.agents.terminus_2.terminus_2 import Command

from power_agent.artifact_mcmc_power import ArtifactCheckpoint, ArtifactMCMCPower
from power_agent.executable_cut_kernel import executable_cut_probabilities, writes_artifact
from power_agent.executable_token_power import ExecutableTokenPower
from power_agent.factorial_artifact_mcmc_power import ExactPolicyState, PartialPolicyTurn
from power_agent.power_mh_kernel import log_mh_ratio
from scripts.run_tb21_v74_executable_token_power import build_config
from tests.test_decision_cut_kernel import scores


@pytest.mark.parametrize('alpha', [2., 1.25])
def test_runtime_alpha_ablation_and_fresh_tool_output(tmp_path, monkeypatch, alpha):
    monkeypatch.setenv('OPENAI_API_KEY', 'test-only-no-network')
    config = build_config(alpha)
    a = config.agents[0]
    # Even accidentally supplied old cache defaults cannot reactivate reuse.
    kwargs = dict(a.kwargs, transition_cache_size=8)
    agent = ExecutableTokenPower(logs_dir=tmp_path, model_name=a.model_name, **kwargs)
    assert agent._fixed_alpha == alpha
    assert agent._proposal_temperature == agent._incumbent_temperature == .8
    assert agent._transition_cache_size == 0
    for text in ('python benchmark.py', 'cat source.py'):
        action = SimpleNamespace(commands=[Command(text, 1.)], feedback='')
        assert agent._transition_cache_key(ArtifactCheckpoint('before', '/app', 0), action, False) is None
    assert agent._mcmc_steps == 8
    assert agent._llm.max_tokens == 80000
    assert agent._decode_ledger.remaining() is None
    assert not agent._final_candidate_selection
    assert not agent._exact_stop_search_on_terminal
    assert not agent.REVIEW_ENABLED
    assert config.n_concurrent_trials == a.n_concurrent == 8
    assert len(config.agents) == config.n_attempts == 1
    assert len(config.datasets[0].task_names) == 16


@pytest.mark.parametrize('text', ['cat > /app/solution.c << EOF', 'echo x >> output.txt',
                                "sed -i 's/a/b/' source.py", "perl -pi -e 's/a/b/' source.py",
                                "Path('solution.py').write_text(code)",
                                "open('solution.py', 'w').write(code)", 'apply_patch << EOF'])
def test_common_write_hints(text):
    assert writes_artifact([text])


@pytest.mark.parametrize('text', ['python benchmark.py', 'cat source.py',
                                'grep -R pattern .', 'sleep 1', 'echo x > /dev/null'])
def test_inspections_and_benchmark_do_not_get_write_bonus(text):
    assert not writes_artifact([text])


def test_old_implementation_survives_many_empty_completions():
    # Long history with the original implementation and later empty confirmations.
    cuts = list(range(40000))
    law = executable_cut_probabilities(cuts, 40000, [0.] * 40000,
                                      [0, 340, 2056, 2602], [340])
    assert law[340] >= .25
    # An empty confirmation outside the local windows receives only uniform mass.
    assert law[3253] == pytest.approx(.02 / 40000)
    assert all(p > 0 for p in law.values())
    assert sum(law.values()) == pytest.approx(1.)


@pytest.mark.parametrize('execution,writes', [([], []), ([0, 3], []), ([0, 3], [0])])
def test_missing_component_fallbacks_normalize(execution, writes):
    law = executable_cut_probabilities([0, 1, 3, 4], 5, [0.] * 5, execution, writes)
    assert sum(law.values()) == pytest.approx(1.)
    assert all(p > 0 for p in law.values())


def test_actual_agent_boundary_extraction_and_draw_reverse():
    agent = object.__new__(ExecutableTokenPower)
    agent._executable_cut_windows = (2, 4, 8)
    agent._executable_surprise_window = 8
    agent._rng = Random(74)
    events = []
    agent._event = lambda name, **data: events.append((name, data))
    def turn(commands):
        return SimpleNamespace(commands=[Command(c, 1.) for c in commands],
                               response=SimpleNamespace(completion_token_ids=[1, 2]),
                               base_logprobs=[-.1, -2.])
    state = ExactPolicyState([turn(['cat > solution.c']), turn([]), turn(['python benchmark.py'])],
                [SimpleNamespace(image='restorable') for _ in range(4)],
                PartialPolicyTurn('prompt', [3, 4], [-.1, -4.], [-.2, -.3], 74))
    assert agent._executable_boundaries(state) == ([0, 4, 6], [0], [2], 6)
    cuts = agent._restorable_token_cuts(state)
    for _ in range(100):
        cut, probability = agent._draw_state_cut(state, cuts)
        assert probability == agent._state_cut_probability(state, cut, cuts)
    assert any(e[1]['is_write_boundary'] for e in events)
    assert all(not e[1]['is_execution_boundary'] for e in events if e[1]['is_empty_boundary'])


def test_revision_metric_ignores_empty_completion_removal_and_extensions(monkeypatch):
    def retain(self, turns, checkpoints, index):
        self._retained = SimpleNamespace(turns=list(turns))
    monkeypatch.setattr(ArtifactMCMCPower, '_retain', retain)
    agent = object.__new__(ExecutableTokenPower)
    events = []
    agent._event = lambda name, **data: events.append((name, data))
    def turn(commands):
        return SimpleNamespace(commands=[Command(c, 1.) for c in commands])
    original = turn(['cat > solution.c'])
    agent._retain([original, turn([])], [], 0)
    agent._retain([original], [], 1)
    agent._retain([original, turn(['python benchmark.py'])], [], 2)
    assert not events
    agent._retain([turn(['cat > different.c']), turn(['python benchmark.py'])], [], 3)
    assert events[-1][1]['write_sequence_changed']


@pytest.mark.parametrize('alpha', [2., 1.25])
def test_enumerated_state_dependent_execution_write_kernel_preserves_target(alpha):
    states = list(itertools.product((0, 1), repeat=4))
    base = [scores(s) for s in states]
    q = [sum(scores(s, .8)) for s in states]
    # The state changes execution presence, write roles, surprisal and normalizers.
    laws = [executable_cut_probabilities(list(range(4)), 4, b,
            [0] + [i for i in range(1, 4) if s[i - 1]],
            [i for i in range(1, 4) if s[i - 1] and s[i]], windows=(1, 2))
            for s, b in zip(states, base)]
    pi = [math.exp(alpha * sum(b)) for b in base]
    pi = [p / sum(pi) for p in pi]
    matrix = [[0.] * 16 for _ in states]
    wrong = [[0.] * 16 for _ in states]
    for i, x in enumerate(states):
        for cut in range(4):
            prefix_q = sum(scores(x[:cut], .8))
            for j, y in enumerate(states):
                if x[:cut] != y[:cut]:
                    continue
                proposal = laws[i][cut] * math.exp(q[j] - prefix_q)
                for m, reverse in ((matrix, laws[j][cut]), (wrong, laws[i][cut])):
                    ratio = log_mh_ratio(alpha, sum(base[i]), sum(base[j]),
                                         q[i], q[j], laws[i][cut], reverse)
                    acceptance = min(1., math.exp(ratio))
                    m[i][j] += proposal * acceptance
                    m[i][i] += proposal * (1 - acceptance)
    assert all(sum(row) == pytest.approx(1.) for row in matrix)
    assert max(abs(pi[i] * matrix[i][j] - pi[j] * matrix[j][i])
               for i in range(16) for j in range(16)) < 1e-14
    assert max(abs(sum(pi[i] * matrix[i][j] for i in range(16)) - pi[j])
               for j in range(16)) < 1e-14
    assert max(abs(sum(pi[i] * wrong[i][j] for i in range(16)) - pi[j])
               for j in range(16)) > 1e-4
