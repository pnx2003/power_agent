import math

import pytest

from power_agent.experience_power_kernel import (
    ExperienceNeighbor, bounded_decision_score, experience_log_mh_ratio,
    memory_advantages, memory_density_ratio_log_target, tilted_logprobs,
)
from power_agent.power_mh_kernel import log_mh_ratio
from scripts.prove_jitrl_power_sampling import verify


def test_tilt_preserves_support_and_zero_beta_prior():
    logp = [math.log(.8), math.log(.2), -math.inf]
    result = tilted_logprobs(logp, [0., 1., 100.], 0.)
    assert result == pytest.approx(logp)
    changed = tilted_logprobs(logp, [0., 1., 100.], 3.)
    assert math.exp(changed[1]) > .8 and changed[2] == -math.inf


def test_constant_success_labels_are_not_an_action_advantage():
    neighbors = [ExperienceNeighbor('read', 1.), ExperienceNeighbor('write', 1.)]
    assert memory_advantages(neighbors, ['read', 'write', 'new'])['advantages'] == {
        'read': 0., 'write': 0., 'new': 0.}


def test_mixed_returns_shrink_and_leave_unseen_actions_neutral():
    neighbors = [ExperienceNeighbor('repeat', 0.), ExperienceNeighbor('repair', 1.)]
    result = memory_advantages(neighbors, ['repeat', 'repair', 'new'], prior_count=2.)
    assert result['baseline'] == .5
    assert result['advantages'] == pytest.approx({'repeat': -1/6, 'repair': 1/6, 'new': 0.})
    assert memory_advantages([], ['new'])['advantages'] == {'new': 0.}


def test_proposal_and_auxiliary_cut_correction_are_retained():
    args = (2., -10., -9., -8., -7., .2, .4)
    original = log_mh_ratio(*args)
    assert experience_log_mh_ratio(2., 0., *args[1:], -.3, .8) == original
    assert experience_log_mh_ratio(2., 3., *args[1:], -.3, .8) == pytest.approx(original+3.3)
    assert experience_log_mh_ratio(2., 3., -10., -9., -8., -7., .2, 0., -.3, .8) == -math.inf


def test_score_counts_decisions_once_and_stays_bounded():
    assert bounded_decision_score([]) == 0.
    assert bounded_decision_score([.6]*20) == pytest.approx(.6)
    assert bounded_decision_score([100., 100.]) == pytest.approx(1.)
    assert bounded_decision_score([1., -1.], gamma=1.) == 0.


def test_label_free_density_ratio_bridge_endpoints_and_probability_shift():
    assert memory_density_ratio_log_target(-10., -8., 2., 0.) == -20.
    assert memory_density_ratio_log_target(-10., -8., 2., 2.) == -16.
    log_target = [memory_density_ratio_log_target(math.log(p), math.log(m), 2., 1.)
                  for p, m in zip([.8, .2], [.1, .9])]
    log_distribution = tilted_logprobs(log_target, [0., 0.], 0.)
    assert math.exp(log_distribution[1]) == pytest.approx(.18/.26)
    with pytest.raises(ValueError):
        memory_density_ratio_log_target(-10., -8., 2., 3.)


def test_finite_target_stationarity_budget_and_normalizer_checks():
    result = verify()
    assert result['experience_target_kernel']['detailed_balance_error'] < 1e-14
    assert result['omitted_experience_term_stationarity_error'] > .01
    example = result['finite_budget_example']
    assert example['target_only_success'] < example['base_pass4'] < example['target_and_proposal_success']
