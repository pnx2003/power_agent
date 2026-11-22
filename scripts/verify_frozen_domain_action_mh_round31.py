"""Finite-state verification of one protected-domain independent MH step."""
import json
import math
from pathlib import Path


def compute(q, potential, value, domain):
    n = len(q)
    transition = [[0. for _ in q] for _ in q]
    coupling = 0.
    for x in range(n):
        if x not in domain:
            transition[x][x] = 1.
            continue
        for y in domain:
            if x == y:
                continue
            alpha = min(1., math.exp(potential[y]-potential[x]))
            transition[x][y] = q[y]*alpha
            coupling += q[x]*q[y]*(1.-alpha)
        transition[x][x] = 1.-sum(transition[x])
    mass = sum(q[x] for x in domain)
    normalizer = sum(q[x]*math.exp(potential[x]) for x in domain)
    stationary = [mass*q[x]*math.exp(potential[x])/normalizer
                  if x in domain else q[x] for x in range(n)]
    after = [sum(q[x]*transition[x][y] for x in range(n)) for y in range(n)]
    gain = sum((after[x]-q[x])*value[x] for x in range(n))
    symmetrized = .5*sum(q[x]*q[y]*
        (min(1., math.exp(potential[y]-potential[x]))-
         min(1., math.exp(potential[x]-potential[y])))*(value[y]-value[x])
        for x in domain for y in domain)
    oscillation = max(potential[x] for x in domain)-min(potential[x] for x in domain)
    bound = .5*mass*mass*(-math.expm1(-oscillation))
    balance_error = max(abs(stationary[x]*transition[x][y]-
                            stationary[y]*transition[y][x])
                        for x in range(n) for y in range(n))
    return dict(gain=gain, symmetrized_gain=symmetrized,
        detailed_balance_max_error=balance_error,
        neutral_step_total_variation=.5*sum(abs(after[x]-q[x]) for x in range(n)),
        coupling_rejection_bound=coupling, potential_range_bound=bound,
        one_step_distribution=after, stationary_distribution=stationary,
        one_step_stationary_max_difference=max(abs(a-b) for a,b in zip(after,stationary)))


def main():
    q = [.2,.3,.1,.4]
    values = [.1,.4,.9,.2]
    scores = [0.,.5,1.,0.]
    domain = {0,1,2}
    aligned = compute(q,scores,values,domain)
    reversed_rank = compute(q,scores,[1.-v for v in values],domain)
    neutral = compute(q,[0.]*4,values,domain)
    assert aligned['gain'] > 0 and reversed_rank['gain'] < 0
    assert aligned['detailed_balance_max_error'] < 1e-12
    assert abs(aligned['gain']-aligned['symmetrized_gain']) < 1e-12
    assert abs(neutral['gain']) < 1e-12
    assert aligned['neutral_step_total_variation'] <= aligned['coupling_rejection_bound']+1e-12
    assert aligned['coupling_rejection_bound'] <= aligned['potential_range_bound']+1e-12
    assert aligned['one_step_stationary_max_difference'] > 0
    report = dict(passed=True, model_GPU_API_VM_calls=0,
        aligned_current_value=aligned, reversed_current_value=reversed_rank,
        zero_potential=neutral,
        small_range_example=dict(potential_range=.02, domain_mass=1.,
            reward_change_absolute_upper_bound=.5*(-math.expm1(-.02))),
        assumptions='Same fixed public prefix, original iid proposal q inside the predeclared valid domain, no censoring; shared resource continuation values fixed for both orientations.',
        missing_guarantees='Historical joint-history ranking is not current same-prefix causal value; paid proposal/encoder/time opportunity cost still has to be subtracted. A single step is not equilibrium.')
    path=Path('artifacts/frozen_domain_action_mh_math_round31_20261012.json')
    path.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(path=str(path),gain=aligned['gain'],
        reversed_gain=reversed_rank['gain'],range02_bound=report['small_range_example']['reward_change_absolute_upper_bound'])))


if __name__=='__main__': main()
