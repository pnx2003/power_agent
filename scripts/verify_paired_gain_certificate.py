"""Exact paired-label gain identity and independent-group confidence audit."""
import json
from pathlib import Path

import numpy as np


def audit_identities():
    rng = np.random.default_rng(2026101117)
    rows = []
    for case in range(256):
        prior = rng.dirichlet(np.ones(3))
        q = rng.uniform(0., 1., 3)
        weights = np.exp(rng.uniform(-3., 3., 3))
        accept = np.minimum(1., weights[None, :]/weights[:, None])
        kernel = prior[None, :]*accept
        kernel[np.diag_indices(3)] += 1-kernel.sum(axis=1)
        gain = float(prior@kernel@q-prior@q)
        for coupling in (0., .5, 1.):
            expected = 0.
            for x in range(3):
                for y in range(3):
                    # Any legal label coupling with the same conditional means.
                    lo, hi = max(0., q[x]+q[y]-1), min(q[x], q[y])
                    p11 = lo+coupling*(hi-lo)
                    joint = {(1,1):p11, (1,0):q[x]-p11,
                             (0,1):q[y]-p11, (0,0):1-q[x]-q[y]+p11}
                    for (yx, yy), probability in joint.items():
                        g = .5*(accept[x,y]-accept[y,x])*(yy-yx)
                        assert -.5 <= g <= .5
                        expected += prior[x]*prior[y]*probability*g
            rows.append(dict(case=case, label_coupling=coupling, gain=gain,
                             paired_mean=expected, error=abs(gain-expected)))
    assert max(r['error'] for r in rows) < 1e-12
    return rows


def audit_exact_confidence():
    # pi=(.5,.5), Q=(.2,.8), W=(1,4): G=.1125 exactly.
    # The symmetrized paired observation is -.375/0/.375.
    support = np.array([-.375, 0., .375])
    probability = np.array([.02, .66, .32])
    gain = float(support@probability)
    rows = []
    for count in (2,4,8,16,32,64,128,256):
        law = np.array([1.])
        for _ in range(count):
            law = np.convolve(law, probability)
        means = .375*np.arange(-count,count+1)/count
        assert abs(float(means@law)-gain) < 1e-12
        for delta in (.01,.05,.1):
            radius = float(np.sqrt(np.log(1/delta)/(2*count)))
            lower = means-radius
            violation = float(law[lower>gain+1e-12].sum())
            assert violation <= delta+1e-12
            for resource_gap in (0., .13):
                certify = float(law[lower-resource_gap>0].sum())
                if gain-resource_gap <= 0:
                    assert certify <= delta+1e-12
                rows.append(dict(independent_groups=count, delta=delta,
                    true_single_update_gain=gain, resource_gap=resource_gap,
                    true_net_gain=gain-resource_gap, hoeffding_radius=radius,
                    exact_lower_bound_violation_probability=violation,
                    exact_probability_of_positive_net_certificate=certify))
    return rows


def audit_missing_labels():
    cases = 0
    for coefficient in (-.5,-.2,0.,.2,.5):
        for observed_x in (None,0,1):
            for observed_y in (None,0,1):
                possible = [coefficient*(y-x) for x in (0,1) for y in (0,1)
                            if (observed_x is None or observed_x==x)
                            and (observed_y is None or observed_y==y)]
                lower, upper = min(possible), max(possible)
                for x in (0,1):
                    for y in (0,1):
                        if (observed_x is None or observed_x==x) and (observed_y is None or observed_y==y):
                            assert lower <= coefficient*(y-x) <= upper
                            cases += 1
    # A negative-gain operator looks positive when all negative pairs disappear.
    support = np.array([-.375,0.,.375])
    probability = np.array([.32,.66,.02])
    complete_case = float(support[1:]@probability[1:]/probability[1:].sum())
    true_gain = float(support@probability)
    assert complete_case>0 and true_gain<0
    return dict(exact_interval_cases=cases, censor_negative_example=dict(
        true_gain=true_gain, complete_case_gain=complete_case,
        conservative_full_ledger_lower_mean=true_gain),
        rule='For k=.5*(Axy-Ayx), take min k*(Ry-Rx) over all missing binary labels consistent with observed ones; if k is missing too use -.5. These bounds are pathwise, so arbitrary censoring does not invalidate the original independent-group lower bound when every planned group remains in the ledger.')


def audit_pair_conditional_requirement():
    # Each label has conditional mean .5 given its own action, yet is a
    # function of the other action. This is not a valid guide continuation.
    observed = 0.
    for x in (0,1):
        for y in (0,1):
            axy = int(x == 0 and y == 1)
            ayx = int(y == 0 and x == 1)
            observed += .25*.5*(axy-ayx)*(x-y)
    assert observed == -.25
    return dict(own_action_marginal_label_means=[.5,.5],
        true_gain_from_constant_Q=0., misleading_paired_mean=observed,
        required='E[R_X | history,X,Y,acceptance randomness]=Q(history,X) and E[R_Y | history,X,Y,acceptance randomness]=Q(history,Y). Marginal calibration given only each own action is insufficient. Shared rollout random numbers are allowed only when these pair-conditional means remain correct.')


def main():
    identities = audit_identities()
    confidence = audit_exact_confidence()
    out = dict(passed=True, identity_cases=len(identities),
        maximum_identity_error=max(r['error'] for r in identities),
        missing_labels=audit_missing_labels(),
        pair_conditional_requirement=audit_pair_conditional_requirement(),
        identity='For IID reference actions X,Y at a fixed state, fixed acceptance A(X,Y), and unbiased continuation labels, g=.5*(A(X,Y)-A(Y,X))*(R_Y-R_X) has E[g]=E[A(X,Y)*(Q(Y)-Q(X))], the gain of one reference-proposal update. Independence of the two labels is not required for this mean identity.',
        confidence='For independent heldout groups with nonnegative fixed weights summing to one, each group mean in [-.5,.5], G>=sum(w_i*g_i)-sqrt(log(1/delta)*sum(w_i^2)/2) with probability at least 1-delta. A fixed valid upper bound on the actual resource opportunity cost must be subtracted for net gain.',
        limitation='Pair-conditional unbiased labels, including conditioning on acceptance randomness, are required; own-action marginal calibration alone is insufficient. Fixed scorer before heldout labels, actual reference action law, matching checkpoint/resources/continuation, no missing-outcome selection, and independent groups. Crossfit models may couple groups; this simple bound does not apply to pooled crossfit predictions without an additional argument. This certifies a single predeclared boundary followed by the frozen reference, not recurrent searched-policy occupancy or RL optimum. Current collected data do not provide a positive certificate.',
        identity_rows=identities, exact_confidence_rows=confidence)
    Path('artifacts/paired_gain_certificate_math_20261011.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({k:v for k,v in out.items() if not k.endswith('_rows')}))
    print(json.dumps([r for r in confidence if r['delta']==.05 and r['independent_groups'] in (8,32,128,256)]))


if __name__ == '__main__':
    main()
