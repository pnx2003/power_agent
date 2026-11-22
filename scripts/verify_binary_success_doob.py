"""Exact finite deterministic trajectory tilt and the correct success moment."""
import itertools
import json
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def main():
    horizon=4;chance=.25;lam=4.;paths=list(itertools.product((0,1),repeat=horizon))
    def base(path):return math.prod(chance if a else 1-chance for a in path)
    def success(path):return all(path)
    def continuation_probability(prefix):
        return chance**(horizon-len(prefix)) if all(prefix) else 0.
    def h(prefix):return 1+math.expm1(lam)*continuation_probability(prefix)
    normalizer=h(())
    tilted=[base(p)*math.exp(lam*success(p))/normalizer for p in paths]
    doob=[];exponential_mean=[]
    for path in paths:
        prefix=();exact=approx=1.
        for action in path:
            options=[prefix+(a,) for a in (0,1)];prob=[1-chance,chance]
            weights=[prob[a]*h(options[a]) for a in (0,1)]
            wrong=[prob[a]*math.exp(lam*continuation_probability(options[a])) for a in (0,1)]
            exact*=weights[action]/sum(weights);approx*=wrong[action]/sum(wrong)
            prefix=prefix+(action,)
        doob.append(exact);exponential_mean.append(approx)
    tv=lambda a,b:sum(abs(x-y) for x,y in zip(a,b))/2
    error=tv(tilted,doob);assert error<1e-14
    out=dict(horizon=horizon,base_action_success_probability=chance,reward_lambda=lam,
        base_terminal_success_probability=chance**horizon,
        tilted_terminal_success_probability=tilted[-1],doob_terminal_success_probability=doob[-1],
        exponential_mean_terminal_success_probability=exponential_mean[-1],
        exact_doob_tv_error=error,exponential_mean_tv_error=tv(tilted,exponential_mean),
        conditional_moment='H(prefix)=1+(exp(lambda)-1)*Pr_base(terminal_success|prefix)',
        action_law='p0(a|prefix)*H(prefix,a)/H(prefix)',
        scope='Oracle success continuation probabilities and deterministic transitions. '
          'Not an LLM calibration result. Finite MH is not the direct Doob draw; protected reasoning remains unmixed. '
          'Stochastic environment cannot generally realize the jointly tilted observation law.',
        benchmark_gain_claim=False)
    (ROOT/'artifacts/binary_success_doob_math_20261011.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out))


if __name__=='__main__':main()
