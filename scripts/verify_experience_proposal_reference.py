"""Audit experience as a proposal versus experience as the reference policy."""
import json
import math
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]


def kernel(reference,proposal,value,lam,correct):
    n=len(reference);out=np.zeros((n,n))
    for x in range(n):
        for y in range(n):
            if x==y:continue
            log_ratio=lam*(value[y]-value[x])
            if correct:
                log_ratio+=math.log(reference[y]/reference[x])+math.log(proposal[x]/proposal[y])
            out[x,y]=proposal[y]*min(1.,math.exp(log_ratio))
        out[x,x]=1-out[x].sum()
    return out


def stationary(k):
    a=k.T-np.eye(len(k));a[-1]=1.;b=np.zeros(len(k));b[-1]=1.
    return np.linalg.solve(a,b)


def main():
    rng=np.random.default_rng(202610113);maximum_balance=maximum_neutral_error=0.
    example=None
    for index in range(128):
        p0=rng.dirichlet(np.ones(5));qm=rng.dirichlet(np.ones(5));value=rng.uniform(0,1,5)
        target=p0*np.exp(2*value);target/=target.sum()
        proper=kernel(p0,qm,value,2.,True)
        flow=target[:,None]*proper
        maximum_balance=max(maximum_balance,float(np.abs(flow-flow.T).max()))
        neutral=p0@kernel(p0,qm,value,0.,True)
        maximum_neutral_error=max(maximum_neutral_error,float(np.abs(neutral-p0).max()))
        assert np.abs(stationary(proper)-target).max()<1e-12
        if index==0:
            wrong=stationary(kernel(p0,qm,value,2.,False))
            memory_target=qm*np.exp(2*value);memory_target/=memory_target.sum()
            assert np.abs(wrong-memory_target).max()<1e-12
            example=dict(base_policy=p0.tolist(),experience_proposal=qm.tolist(),
                base_reference_target=target.tolist(),uncorrected_stationary=wrong.tolist(),
                wrong_reference_tv=float(np.abs(wrong-target).sum()/2))
    assert maximum_balance<1e-12 and maximum_neutral_error<1e-12
    out=dict(distributions=128,maximum_balance_error=maximum_balance,
        maximum_base_reference_neutral_error=maximum_neutral_error,example=example,
        conclusion='For an original-policy reference target p0*exp(lambda*v), '
          'an experience proposal qm requires both likelihood and actual-q ratios. '
          'Value-only acceptance instead targets qm*exp(lambda*v).',
        scope='Fixed conditional action space and fixed scalar value. Proxy value '
          'is not true optimal soft Q; finite steps and added cost need real evidence.',
        benchmark_gain_claim=False)
    p=ROOT/'artifacts/experience_proposal_reference_math_20261011.json'
    p.write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out))


if __name__=='__main__':main()
