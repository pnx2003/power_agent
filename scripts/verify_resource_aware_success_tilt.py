"""Exact finite resource-MDP audit; this supplies no deployed value certificate."""
import json
from pathlib import Path

import numpy as np


def main():
    rng = np.random.default_rng(2026101116)
    horizon = 8
    c = np.expm1(3.)
    rows = []
    for case in range(256):
        pi = rng.dirichlet(np.ones(3), size=2)
        transition = np.zeros((2, 3, 2))
        transition[0, :, 1] = rng.uniform(.005, .35, 3)
        transition[0, :, 0] = 1-transition[0, :, 1]
        transition[1, :, 1] = 1.
        base = np.zeros((horizon+1, 2))
        base[0] = [0., 1.]
        for b in range(1, horizon+1):
            base[b] = np.sum(pi*(transition@base[b-1]), axis=1)
        for cost in (1, 2, 3):
            delta = .1
            estimated = np.zeros_like(base)
            exact = np.zeros_like(base)
            guarded = np.zeros_like(base)
            paid_fallback = np.zeros_like(base)
            for value in (estimated, exact, guarded, paid_fallback):
                value[0] = base[0]
            errors = []
            bounds = []
            authorized = 0
            refused = 0
            for b in range(1, horizon+1):
                if b <= cost:
                    for value in (estimated, exact, guarded, paid_fallback):
                        value[b] = np.sum(pi*(transition@value[b-1]), axis=1)
                    continue
                # Head proposal remains pi; after scoring, only b-cost remains.
                q = transition@base[b-cost-1]
                qhat = np.clip(q+rng.uniform(-delta, delta, q.shape), 0., 1.)
                mean = np.sum(pi*qhat, axis=1)
                centered = qhat-mean[:, None]
                variance = np.sum(pi*centered**2, axis=1)
                mad = np.sum(pi*abs(centered), axis=1)
                resource_gap = base[b]-np.sum(pi*q, axis=1)
                proposal = pi*(1+c*qhat)/(1+c*mean[:, None])
                exact_mean = np.sum(pi*q, axis=1)
                exact_proposal = pi*(1+c*q)/(1+c*exact_mean[:, None])
                covariance = np.sum(pi*(q-exact_mean[:, None])*centered, axis=1)
                advantage = np.sum(proposal*q, axis=1)-base[b]
                identity = c*covariance/(1+c*mean)-resource_gap
                lower = c*(variance-delta*mad)/(1+c*mean)-resource_gap
                allow = lower >= 0
                authorized += int(np.sum(allow))
                refused += int(np.sum(~allow))
                errors.append(float(np.max(abs(advantage-identity))))
                bounds.append(float(np.max(lower-advantage)))
                estimated[b] = np.sum(proposal*(transition@estimated[b-cost-1]), axis=1)
                exact[b] = np.sum(exact_proposal*(transition@exact[b-cost-1]), axis=1)
                # The guard is known before paying cost in this exact-table model.
                scored = np.sum(proposal*(transition@guarded[b-cost-1]), axis=1)
                free_fallback = np.sum(pi*(transition@guarded[b-1]), axis=1)
                guarded[b] = np.where(allow, scored, free_fallback)
                # If the score cost was already spent, refusal cannot restore it.
                paid_policy = np.where(allow[:, None], proposal, pi)
                paid_fallback[b] = np.sum(paid_policy*(transition@paid_fallback[b-cost-1]), axis=1)
            rows.append(dict(case=case, score_resource_cost=cost,
                estimated_gain=float(estimated[-1, 0]-base[-1, 0]),
                exact_value_gain=float(exact[-1, 0]-base[-1, 0]),
                preauthorized_guard_gain=float(guarded[-1, 0]-base[-1, 0]),
                already_paid_fallback_gain=float(paid_fallback[-1, 0]-base[-1, 0]),
                maximum_identity_error=max(errors), maximum_lower_bound_violation=max(bounds),
                authorized_states=authorized, refused_states=refused))
    passed = all(r['maximum_identity_error'] < 1e-12
                 and r['maximum_lower_bound_violation'] < 1e-12
                 and r['preauthorized_guard_gain'] >= -1e-12 for r in rows)
    summary = {str(cost): dict(cases=256,
        exact_value_losses=sum(r['exact_value_gain'] < -1e-12 for r in rows if r['score_resource_cost'] == cost),
        estimated_value_losses=sum(r['estimated_gain'] < -1e-12 for r in rows if r['score_resource_cost'] == cost),
        preauthorized_guard_losses=sum(r['preauthorized_guard_gain'] < -1e-12 for r in rows if r['score_resource_cost'] == cost),
        already_paid_fallback_losses=sum(r['already_paid_fallback_gain'] < -1e-12 for r in rows if r['score_resource_cost'] == cost)) for cost in (1, 2, 3)}
    out = dict(passed=passed, summary=summary, rows=rows,
        identity='Net local advantage = c Cov_pi(Q_short,Qhat)/(1+c E_pi Qhat) - [V_base(h,b)-E_pi Q_short]. Here Q_short uses the actual remaining resource b-d after scoring and the frozen reference continuation.',
        certificate='Uniform |Qhat-Q_short|<=delta gives lower bound c*(Var_pi(Qhat)-delta*MAD_pi(Qhat))/(1+c*mean)-resource_gap. Nonnegative bounds available before paying score cost give policy improvement by resource-MDP induction, with free reference fallback.',
        limitation='Finite exact known tables, one deterministic scalar resource, stationary head proposal and fixed dynamics. No current Qwen critic pointwise certificate or cost-gap bound is supplied. Online model scoring may already spend resources before the guard is known; then fallback is not free and this theorem does not apply. Exact continuation Q does not by itself guarantee improvement at equal total budget. No benchmark gain or money-cost claim.')
    Path('artifacts/resource_aware_success_tilt_math_20261011.json').write_text(json.dumps(out, indent=2)+'\n')
    print(json.dumps({k:v for k,v in out.items() if k != 'rows'}))
    assert passed


if __name__ == '__main__':
    main()
