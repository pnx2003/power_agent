"""Preserve reward magnitude when paired supervision targets expected score."""
import json
import math
from pathlib import Path
import random


def softplus(x):
    return max(x, 0.) + math.log1p(math.exp(-abs(x)))


def main():
    rng = random.Random(2026102021)
    grades = [0., .167, .5, .833, 1.]
    checks = 0
    max_gap = 0.
    for _ in range(256):
        raw = [rng.random() for _ in range(len(grades)**2)]
        joint = [w/sum(raw) for w in raw]
        u = v = expected_difference = 0.
        for i, rx in enumerate(grades):
            for j, ry in enumerate(grades):
                weight = joint[i*len(grades)+j]
                difference = ry-rx
                u += weight*max(difference,0.)
                v += weight*max(-difference,0.)
                expected_difference += weight*difference
        assert abs(u-v-expected_difference)<1e-12
        optimum = math.log(u/v)
        minimum = u*softplus(-optimum)+v*softplus(optimum)
        for score in [-4., -1., -.1, 0., .1, 1., 4.]:
            risk = sum(weight*(abs(grades[j]-grades[i])*softplus(-score if grades[j]>grades[i] else score))
                       for i in range(len(grades)) for j in range(len(grades))
                       for weight in [joint[i*len(grades)+j]])
            expected_risk = u*softplus(-score)+v*softplus(score)
            assert abs(risk-expected_risk)<1e-12
            wrong = (score>=0)!=(expected_difference>=0)
            regret = abs(expected_difference) if wrong else 0.
            bound = math.sqrt(max(0.,2*(u+v)*(risk-minimum)))
            assert regret<=bound+1e-12
            max_gap=max(max_gap,regret-bound)
            checks+=1
    # Legal bounded grade pairs: (0,1) with probability .1 and
    # (.05,0) with probability .9. The ordinal majority chooses X.
    delta=.1*1-.9*.05
    ordinal_logit=math.log(.1/.9)
    magnitude_logit=math.log(.1/(.9*.05))
    assert delta>0 and ordinal_logit<0 and magnitude_logit>0
    result=dict(passed=True,joint_reward_laws=256,score_checks=checks,
        target='Expected original benchmark reward Q=E[R], not only probability of receiving reward1',
        loss='abs(T)*softplus(-sign(T)*f); T=RY-RX. T0 contributes zero loss and keeps original pair/group denominator.',
        identity='u=E[max(T,0)],v=E[max(-T,0)]; u-v=E[RY]-E[RX]. Optimum f=log(u/v) has the expected reward difference sign.',
        regret='For each fixed resource/history conditional pair, ranking regret<=sqrt(2 E[abs(T)] * logistic excess risk). Boundary u0/v0 uses extended optimum; all-tie loss0 has no ranking preference.',
        ordinal_counterexample=dict(positive_probability=.1,positive_difference=1.,negative_probability=.9,negative_difference=-.05,expected_reward_difference=delta,ordinal_logit=ordinal_logit,magnitude_aware_logit=magnitude_logit),
        maximum_regret_minus_bound=max_gap,
        current_usage='Math only. External TMax binary labels and collector validity contract remain unchanged. Skills graded raw rewards remain graded in reports; no Skills labels enter selector fitting.',
        limits='Population calibration statement for fixed conditional Q/resources and a fixed scorer; not finite training generalization, exchangeability, or net cost opportunity proof. No new actor, VM, fitted model or baseline call.')
    p=Path('/cpfs01/pnx/power_agent/artifacts/graded_paired_reward_math_20261011.json')
    p.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
