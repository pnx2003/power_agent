"""Finite audits: weighted estimation, success search, and action conditioning."""
import itertools
import json
import math
from pathlib import Path
import random


def mean(values, weights):
    return sum(x*w for x,w in zip(values, weights))


def main():
    rng = random.Random(20261011015)
    rows = []
    for _ in range(256):
        raw = [rng.uniform(.1, 1.) for _ in range(4)]
        weights = [x/sum(raw) for x in raw]
        q = [rng.uniform(.01, .99) for _ in raw]
        costs = [rng.uniform(.5, 4.) for _ in raw]
        keep = [rng.uniform(.1, 1.) for _ in raw]
        splits = [rng.randint(1, 5) for _ in raw]
        target = mean(q, weights)
        # Sum exact probabilities over keep and terminal outcomes, per parent.
        actual = 0.
        variance = 0.
        for w, rate, p, m in zip(weights, q, keep, splits):
            first = second = 0.
            for successes in range(m+1):
                prob = p*math.comb(m, successes)*rate**successes*(1-rate)**(m-successes)
                estimate = w*successes/(m*p)
                first += prob*estimate
                second += prob*estimate**2
            actual += first
            formula = w*w*((rate*(1-rate)/m+rate*rate)/p-rate*rate)
            variance = max(variance, abs(second-first*first-formula))
        # Continuous Neyman allocation with fixed continuation cost, conditional prefixes.
        budget = 100.
        v = [rate*(1-rate) for rate in q]
        scale = sum(w*math.sqrt(var*k) for w,var,k in zip(weights,v,costs))
        n = [budget*w*math.sqrt(var/k)/scale for w,var,k in zip(weights,v,costs)]
        allocation_cost = sum(k*count for k,count in zip(costs,n))
        optimum = scale*scale/budget
        achieved = sum(w*w*var/count for w,var,count in zip(weights,v,n))
        random_raw = [rng.uniform(.1, 1.) for _ in raw]
        factor = budget/sum(k*count for k,count in zip(costs,random_raw))
        random_n = [factor*count for count in random_raw]
        alternative = sum(w*w*var/count for w,var,count in zip(weights,v,random_n))
        rows.append(dict(expectation_error=abs(actual-target), variance_identity_error=variance,
                         budget_error=abs(allocation_cost-budget), optimum_error=abs(achieved-optimum),
                         alternative_minus_optimum=alternative-optimum,
                         naive_without_keep_correction=mean([p*r for p,r in zip(keep,q)],weights),
                         true_reference_success=target))
    # A score depending only on current history cancels from action normalization.
    prior = [.15, .25, .6]
    history_score = .87
    c = math.expm1(2.)
    unnormalized = [p*(1+c*history_score) for p in prior]
    tilted = [p/sum(unnormalized) for p in unnormalized]
    # Pair-ordering accuracy does not control value-weighted covariance.
    q = [0., .001, .002, .003, 1.]
    score = [.1, .2, .3, .4, 0.]
    pi = [.2]*5
    pairs = list(itertools.combinations(range(5), 2))
    pair_accuracy = sum(score[i] < score[j] for i,j in pairs)/len(pairs)
    covariance = mean([a*b for a,b in zip(q,score)], pi)-mean(q,pi)*mean(score,pi)
    new_pi = [p*(1+c*s) for p,s in zip(pi,score)]
    new_pi = [p/sum(new_pi) for p in new_pi]
    # Conditional success search and probability-estimation allocations differ.
    rates = [.1, .9]
    allocations = [(i, 4-i) for i in range(5)]
    search = [dict(counts=n, probability_at_least_one=1-math.prod((1-rate)**count for rate,count in zip(rates,n)))
              for n in allocations]
    report = dict(cases=len(rows),
        max_expectation_error=max(r['expectation_error'] for r in rows),
        max_variance_identity_error=max(r['variance_identity_error'] for r in rows),
        max_neyman_budget_error=max(r['budget_error'] for r in rows),
        max_neyman_optimum_error=max(r['optimum_error'] for r in rows),
        minimum_random_allocation_excess_variance=min(r['alternative_minus_optimum'] for r in rows),
        biased_naive_cases=sum(r['naive_without_keep_correction'] < r['true_reference_success'] for r in rows),
        history_only_score=dict(prior=prior,tilt=tilted,maximum_change=max(abs(a-b) for a,b in zip(prior,tilted))),
        rank_counterexample=dict(true_q=q,score=score,pair_order_accuracy=pair_accuracy,
                                 covariance=covariance,prior_success=mean(q,pi),tilted_success=mean(q,new_pi),
                                 scope='Pair order on true fractional Q, not binary classification AUC.'),
        distinct_objectives=dict(q=rates,budget=4,variance_optimal_continuous_counts=[2,2],
                                 independent_continuation_search=search),
        assumptions=['Exact current-prefix conditional continuation law and cloneable full environment state.',
                     'Independent continuations conditional on each prefix; positive roulette survival probability.',
                     'All estimator terms completed; allocation cost fixed/known in this finite conditional model.',
                     'Historical approximate scores and actual agent clone costs are not certified by this audit.'],
        conclusion='Weight correction preserves expectation; it does not establish better terminal artifact selection under fixed agent cost.')
    assert report['max_expectation_error'] < 1e-12
    assert report['max_variance_identity_error'] < 1e-12
    assert report['minimum_random_allocation_excess_variance'] >= -1e-12
    assert covariance < 0 and pair_accuracy > .5
    path=Path(__file__).resolve().parents[1]/'artifacts/weighted_splitting_objectives_math_20261011.json'
    path.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
