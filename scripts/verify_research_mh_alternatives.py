"""Enumerable audits of preference, independent and pseudo-marginal MH ideas.

These verify specified toy distributions, not benchmark improvement. All kernels
are integrated exactly over their finite randomness rather than simulated.
"""
import itertools
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def stationary(kernel):
    n = len(kernel)
    a = kernel.T - np.eye(n)
    a[-1] = 1
    b = np.zeros(n)
    b[-1] = 1
    return np.linalg.solve(a, b)


def tv(a, b):
    return float(np.abs(a - b).sum() / 2)


def pref_accept(n, p, ratio):
    return sum(math.comb(n, k) * p**k * (1-p)**(n-k)
               * min(1., ratio*k/(n-k+1)) for k in range(n+1))


def pref_kernel(base, proposal, strengths, n, plugin=False):
    kernel = np.zeros_like(proposal)
    for x in range(len(base)):
        for y in range(len(base)):
            if x == y:
                continue
            p = strengths[y] / (strengths[x]+strengths[y])
            r = base[y]*proposal[y, x]/(base[x]*proposal[x, y])
            if plugin:
                # A common smoothed empirical-odds plug-in: deliberately invalid.
                a = sum(math.comb(n, k)*p**k*(1-p)**(n-k)
                        * min(1., r*(k+1)/(n-k+1)) for k in range(n+1))
            else:
                a = pref_accept(n, p, r)
            kernel[x, y] = proposal[x, y]*a
        kernel[x, x] = 1-kernel[x].sum()
    return kernel


def preference_audit():
    base = np.array([.15, .55, .30])
    proposal = np.array([[.1, .6, .3], [.2, .2, .6], [.7, .1, .2]])
    strength = np.array([.2, 1., 7.])
    target = base*strength; target /= target.sum()
    rows = []
    for n in [1, 2, 3, 5, 10, 25]:
        kernel = pref_kernel(base, proposal, strength, n)
        flow = target[:, None]*kernel
        residual = float(np.max(np.abs(flow-flow.T)))
        assert residual < 1e-12
        plugin = pref_kernel(base, proposal, strength, n, plugin=True)
        rows.append(dict(votes=n, detailed_balance_error=residual,
            exact_stationary_tv=tv(stationary(kernel), target),
            smoothed_plugin_stationary_tv=tv(stationary(plugin), target)))
    # Reciprocal comparisons can still have nonzero cycle circulation: no global
    # Bradley--Terry strength exists for a .9 win probability around a 3-cycle.
    cyclic = np.array([[.5, .9, .1], [.1, .5, .9], [.9, .1, .5]])
    ck = .5*cyclic; np.fill_diagonal(ck, 0)
    np.fill_diagonal(ck, 1-ck.sum(axis=1))
    cs = stationary(ck)
    flow = cs[:, None]*ck
    return dict(target=target.tolist(), checks=rows,
        cyclic_judge=dict(log_odds_cycle_sum=3*math.log(9),
            stationary_distribution=cs.tolist(),
            maximum_stationary_flow_asymmetry=float(np.abs(flow-flow.T).max()),
            has_global_bradley_terry_strength=False))


def independence_kernel(q, weights):
    kernel = np.zeros((len(q), len(q)))
    for x in range(len(q)):
        for y in range(len(q)):
            if x != y:
                kernel[x, y] = q[y]*min(1., weights[y]/weights[x])
        kernel[x, x] = 1-kernel[x].sum()
    return kernel


def sir_distribution(q, weights, m):
    out = np.zeros(len(q))
    for candidates in itertools.product(range(len(q)), repeat=m):
        probability = math.prod(q[x] for x in candidates)
        normalizer = sum(weights[x] for x in candidates)
        for x in candidates:
            out[x] += probability*weights[x]/normalizer
    return out


def divergences(a, target):
    return dict(tv=tv(a, target), kl=float(np.sum(a*np.log(a/target))),
        reverse_kl=float(np.sum(target*np.log(target/a))),
        chi_square=float(np.sum((a-target)**2/target)))


def independence_audit():
    rng = np.random.default_rng(20261011)
    scenarios = [(np.array([.96, .03, .01]), np.array([1., 2., 40.]))]
    scenarios += [(rng.dirichlet(np.ones(3)), np.exp(rng.uniform(-3, 3, 3)))
                  for _ in range(30)]
    rows = []; maximum_violation = 0.
    for i, (q, weights) in enumerate(scenarios):
        target = q*weights; target /= target.sum()
        kernel = independence_kernel(q, weights)
        mh = q.copy()
        for m in range(1, 7):
            if m > 1:
                mh = mh@kernel
            sir = sir_distribution(q, weights, m)
            dm, ds = divergences(mh, target), divergences(sir, target)
            for key in dm:
                maximum_violation = max(maximum_violation, dm[key]-ds[key])
                assert dm[key] <= ds[key]+1e-12
            if i == 0:
                rows.append(dict(candidates=m, mh=mh.tolist(), sir=sir.tolist(),
                    mh_divergences=dm, sir_divergences=ds,
                    target=target.tolist()))
    return dict(scenarios=len(scenarios), candidate_budgets=list(range(1, 7)),
        divergences_checked=['tv','kl','reverse_kl','chi_square'],
        maximum_dominance_violation=maximum_violation, rare_candidate_example=rows,
        scope='IID complete candidates; independence MH starts at first candidate. '
              'Does not imply local-prefix MH dominates sequential SMC or true reward.')


def pseudo_marginal_audit():
    # One continuation gives an unbiased, strictly positive estimate of H(x).
    base = np.array([.6, .4]); success = np.array([.01, .5])
    c = math.expm1(4)
    estimates = np.array([1., 1+c])
    auxiliary = np.stack((1-success, success), axis=1)
    states = list(itertools.product(range(2), repeat=2))
    extended = np.array([base[x]*auxiliary[x,u]*estimates[u] for x,u in states])
    extended /= extended.sum()
    target = base*(1+c*success); target /= target.sum()
    kernel = np.zeros((4, 4))
    for i,(x,u) in enumerate(states):
        for j,(y,v) in enumerate(states):
            if i != j:
                kernel[i,j] = base[y]*auxiliary[y,v]*min(1.,estimates[v]/estimates[u])
        kernel[i,i] = 1-kernel[i].sum()
    flow = extended[:,None]*kernel
    assert np.max(np.abs(flow-flow.T)) < 1e-12
    st = stationary(kernel).reshape(2,2).sum(axis=1)
    assert tv(st,target) < 1e-12
    # Refreshing the incumbent's estimate on every comparison loses exactness.
    noisy = np.zeros((2,2))
    for x in range(2):
        for y in range(2):
            if x == y: continue
            a = sum(auxiliary[x,u]*auxiliary[y,v]*min(1.,estimates[v]/estimates[u])
                    for u,v in itertools.product(range(2), repeat=2))
            noisy[x,y] = base[y]*a
        noisy[x,x] = 1-noisy[x].sum()
    return dict(base=base.tolist(), continuation_success=success.tolist(),
        target=target.tolist(), exact_marginal=st.tolist(),
        detailed_balance_error=float(np.abs(flow-flow.T).max()),
        refresh_both_stationary=stationary(noisy).tolist(),
        refresh_both_tv=tv(stationary(noisy),target),
        scope='Fixed restorable state, exact continuation law and retained auxiliary '
              'estimate on rejection; continuation computation is charged. '
              'Using a proxy terminal event targets the proxy, not hidden reward.')


def finite_reward_gain_audit():
    # One independence-MH update has an exact reward-gain identity. This does
    # not require convergence or a claim that the critic equals the reward.
    q = np.array([.35, .45, .12, .08])
    reward = np.array([0., 0., 1., 1.]); p = float(q@reward)
    examples = dict(correct_ranking=np.array([.1, .2, .7, .9]),
        auroc_good_but_large_wrong_gap=np.array([.48, .50, .51, 0.]))
    rows = {}
    for name, value in examples.items():
        weights = np.exp(4*value); kernel = independence_kernel(q,weights)
        actual = float(q@kernel@reward-q@reward)
        symmetric = sum(.5*q[x]*q[y]*(min(1.,weights[y]/weights[x])
                        -min(1.,weights[x]/weights[y]))*(reward[y]-reward[x])
                        for x,y in itertools.product(range(len(q)),repeat=2))
        successes = [x for x in range(len(q)) if reward[x]==1]
        failures = [x for x in range(len(q)) if reward[x]==0]
        rank = sum(q[s]/p*q[f]/(1-p)*
                   (float(value[s]>value[f])+.5*float(value[s]==value[f]))
                   for s,f in itertools.product(successes,failures))
        weighted = sum(q[s]/p*q[f]/(1-p)*
            np.sign(value[s]-value[f])*(-math.expm1(-4*abs(value[s]-value[f])))
            for s,f in itertools.product(successes,failures))
        assert abs(actual-symmetric) < 1e-12
        assert abs(actual-p*(1-p)*weighted) < 1e-12
        rows[name] = dict(base_success=p, one_update_success=p+actual,
            reward_gain=actual, ranking_auroc=rank, weighted_rank_gain=weighted)
    assert rows['correct_ranking']['reward_gain'] > 0
    assert rows['auroc_good_but_large_wrong_gap']['ranking_auroc'] > .5
    assert rows['auroc_good_but_large_wrong_gap']['reward_gain'] < 0
    return dict(examples=rows,
        scope='X,Y IID from one fixed-prefix continuation policy; bounded scalar '
              'critic and one independence-MH update. Positive weighted pair '
              'ranking, not merely AUROC>.5, controls true binary reward gain.')


def main():
    out = dict(preference=preference_audit(), independence=independence_audit(),
               pseudo_marginal=pseudo_marginal_audit(), finite_reward_gain=finite_reward_gain_audit(),
               benchmark_improvement_claim=False)
    path = ROOT/'artifacts/research_mh_alternatives_math_20261011.json'
    path.write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(dict(output=str(path),
        preference_max_balance_error=max(r['detailed_balance_error'] for r in out['preference']['checks']),
        cyclic_log_odds_sum=out['preference']['cyclic_judge']['log_odds_cycle_sum'],
        independent_dominance_cases=31*6*4,
        independent_max_violation=out['independence']['maximum_dominance_violation'],
        pseudo_marginal_refresh_tv=out['pseudo_marginal']['refresh_both_tv'],
        weighted_rank_examples=out['finite_reward_gain']['examples'])))


if __name__ == '__main__':
    main()
