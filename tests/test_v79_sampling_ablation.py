import asyncio
import math
from types import SimpleNamespace

import pytest

from power_agent.cost_aware_token_power import CostAwareTokenPower
from power_agent.experience_sampling_ablation import ARMS, ExperienceSamplingAblation
from power_agent.experience_token_power import ExperienceTokenPower
from power_agent.power_mh_kernel import log_mh_ratio


@pytest.mark.parametrize('arm', ARMS)
def test_actual_target_and_proposal_scores_preserve_detailed_balance(arm):
    # Enumerate a two-answer problem. Incorrectly dropping q changes its invariant law.
    agent = object.__new__(ExperienceSamplingAblation)
    agent._fixed_alpha = 1.5
    use_memory, beta = ARMS[arm]
    p0, pm = [.8, .2], [.3, .7]
    q = pm if use_memory else p0
    states = [SimpleNamespace(turns=[SimpleNamespace(
        response=SimpleNamespace(extra={'target_logprobs': [(1.5-beta)*math.log(p0[i])+beta*math.log(pm[i])]}),
        proposal_logprobs=[math.log(q[i])])], partial=None) for i in range(2)]
    scores = [agent._exact_scores(s) for s in states]
    mass = [math.exp(1.5*p) for p, _ in scores]
    pi = [v/sum(mass) for v in mass]
    def transition(i, j):
        ratio = log_mh_ratio(1.5, scores[i][0], scores[j][0], scores[i][1], scores[j][1], 1., 1.)
        return q[j]*math.exp(min(0., ratio))
    assert pi[0]*transition(0, 1) == pytest.approx(pi[1]*transition(1, 0), abs=1e-14)
    if arm == 'proposal':
        assert pi[0] == pytest.approx(.8**1.5/(.8**1.5+.2**1.5))


@pytest.mark.parametrize('enabled', [False, True])
def test_pure_arm_does_not_inject_experience_into_actor(monkeypatch, enabled):
    agent = object.__new__(ExperienceTokenPower)
    agent._experience_context = SimpleNamespace(select=lambda instruction: ('FROZEN GUIDE', ['source']))
    agent._experience_use_guide = enabled
    agent._fixed_alpha, agent._experience_beta = 1.5, 0.
    configured = []
    agent._llm = SimpleNamespace(configure_experience=lambda *args: configured.append(args))
    agent._event = lambda *args, **kwargs: None
    agent._sampling_target = lambda: 'p0^1.5'
    async def loop(self, initial, chat, instruction):
        return initial
    monkeypatch.setattr(CostAwareTokenPower, '_run_agent_loop', loop)
    prompt = asyncio.run(agent._run_agent_loop('TASK', None, 'TASK'))
    assert prompt == ('TASKFROZEN GUIDE' if enabled else 'TASK')
    assert configured[0][0] == ('FROZEN GUIDE' if enabled else '')


def test_uniform_cut_reverse_probability_changes_with_restorable_support():
    agent = object.__new__(ExperienceSamplingAblation)
    assert agent._state_cut_probability(None, 2, [0, 1, 2]) == pytest.approx(1/3)
    assert agent._state_cut_probability(None, 2, [0, 1, 2, 3]) == .25
    assert agent._state_cut_probability(None, 2, [0, 1]) == 0.
