"""Independent finite math for a stochastic pair comparator; no labels/actors."""
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import numpy as np


def gain(q, values, prefer_y, success, kappa):
    alpha = success * (math.exp(-kappa) + (1 - math.exp(-kappa)) * prefer_y)
    delta = values[None, :] - values[:, None]
    joint = q[:, None] * q[None, :]
    direct = float(np.sum(joint * alpha * delta))
    correctness_term = float((1 - math.exp(-kappa)) / 2 * np.sum(joint * success * (2 * prefer_y - 1) * delta))
    return direct, correctness_term


def main():
    q = np.array([.2, .3, .5]); values = np.array([.1, .4, .9]); kappa = 1.
    delta = values[None, :] - values[:, None]
    prefer = np.where(delta > 0, .8, np.where(delta < 0, .2, .5))
    success = np.array([[1., .7, .4], [.7, 1., .9], [.4, .9, 1.]])
    direct, identity = gain(q, values, prefer, success, kappa)
    assert abs(direct - identity) < 1e-14 and direct > 0
    failed_direct, failed_identity = gain(q, values, prefer, np.triu(np.ones((3, 3))), kappa)
    assert abs(failed_direct - failed_identity) > .01
    cyclic = np.array([[.5, .8, .2], [.2, .5, .8], [.8, .2, .5]])
    alpha = math.exp(-kappa) + (1 - math.exp(-kappa)) * cyclic
    ratio = (alpha[0, 1] / alpha[1, 0]) * (alpha[1, 2] / alpha[2, 1]) * (alpha[2, 0] / alpha[0, 2])
    assert ratio > 1.
    uniform = np.ones(3) / 3
    kernel = alpha / 3
    np.fill_diagonal(kernel, 0.)
    np.fill_diagonal(kernel, 1 - kernel.sum(axis=1))
    assert np.allclose(uniform @ kernel, uniform)
    flow = uniform[:, None] * kernel
    assert not np.allclose(flow, flow.T)
    out = Path('/cpfs01/pnx/power_agent/artifacts/online_pair_judge_independent_math_round32_20261012.json')
    report = dict(at=datetime.now(timezone.utc).isoformat(), finite_proof_passed=True, kappa=kappa,
        comparator_law='Orientation-symmetrized r(x,y)=P(proposal y wins); r(y,x)=1-r(x,y) if successful strict A/B comparator has identical swapped presentation law.',
        conditional_resource_assumptions=['iid complete X,Y from the same q/domain', 'identical paid continuation-resource and environment/queue law for QX,QY', 'success/validity gate exchange-symmetric', 'presentation RNG independent of actor RNG/state/outcome', 'no hidden reward access'],
        acceptance='Successful binaryjudge: alpha=e^-kappa+(1-e^-kappa)*r; failed judge alpha=0 (primary protected).',
        paid_gain='(1-e^-kappa)/2 * E[s(X,Y)*abs(QY-QX)*(2*c_pair(X,Y)-1)]',
        weighted_accuracy='Correctness is weighted by actual absolute continuation-value difference and valid success probability; ordinary unweighted comparator accuracy >1/2 is insufficient.',
        finite_valid_gain=direct, identity_gain=identity, numerical_residual=abs(direct-identity),
        asymmetric_success_counterexample=dict(actual_gain=failed_direct, invalid_symmetric_formula=failed_identity),
        cyclic_comparator=dict(cycle_acceptance_ratio_product=ratio, reversible_measure_possible=False, stationary_uniform_verified=True, max_detailed_balance_residual=float(np.max(abs(flow-flow.T)))),
        finite_index_interpretation='For one frozen complete candidate pair and one successful fixed winner, scores1/0 define a local two-index Gibbs target; one always-other MH move from primary is not exact equilibrium sampling. Across different pairs, these scores need not be differences of any single action potential.',
        net_cost='Paid gain must subtract full-guide versus common-paid-resource primary opportunity loss, including real proposal and judge tokens/wall time. Positive comparator correctness does not guarantee net same-budget reward gain.',
        actual_native_status='No iid, symmetric censoring, common continuation, deadline or server-load transport assumption proved for real agents. Native protection/domain/timeout policies must be reported rather than assumed.',
        model_API_VM_GPU_label_calls=0)
    out.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(dict(output=str(out), passed=True, numerical_residual=report['numerical_residual'], cycle_ratio=ratio)))


if __name__ == '__main__': main()
