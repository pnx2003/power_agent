import pytest

from scripts.audit_power_mh_math import matrix_report


@pytest.mark.parametrize('window,global_probability', [(0, 1.), (1, .125), (2, .1)])
def test_enumerated_variable_length_agent_tree_has_correct_invariant_distribution(window, global_probability):
    report = matrix_report(window, global_probability)
    assert report['detailed_balance_max_error'] < 1e-14
    assert report['stationarity_tv'] < 1e-14


def test_retry_and_busy_gating_counterexamples():
    assert matrix_report(retry_invalid=True)['stationarity_tv'] > .001
    assert matrix_report(busy_skip=True)['stationarity_tv'] > .001
