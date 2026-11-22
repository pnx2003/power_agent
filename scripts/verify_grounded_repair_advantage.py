"""Conditional repair value identity; no deployment calibration claim."""
from datetime import datetime,timezone
import json
import numpy as np
from scripts.probe_public_agent_rrm import ROOT


def audit():
    rng=np.random.default_rng(2026101301);maximum=0.
    for _ in range(1024):
        s,t,f,r,d,c=rng.uniform(0,1,6)
        # Common-prefix coupling: only an alarm causes an intervention.
        # t=P(alarm|baseline failure), f=P(alarm|baseline success).
        # r=P(new success|alarm,baseline failure),
        # d=P(new failure|alarm,baseline success).
        mass=np.array([(1-s)*(1-t),(1-s)*t,s*(1-f),s*f])
        new_reward=float(mass@np.array([0,r,1,1-d]))
        alarm=(1-s)*t+s*f
        gain=new_reward-s
        identity=(1-s)*t*r-s*f*d
        net=gain-c*alarm
        maximum=max(maximum,abs(gain-identity))
        assert abs(gain-identity)<1e-12
        assert abs(net-((1-s)*t*(r-c)-s*f*(d+c)))<1e-12
    # Identical detector accuracy can help or hurt depending on repair quality.
    s,t,f=.5,.8,.1
    examples=[]
    for r,d in [(0.,1.),(.5,.1),(1.,0.)]:
        examples.append(dict(s=s,sensitivity=t,false_alarm_rate=f,repair_probability=r,
            damage_probability=d,gain=(1-s)*t*r-s*f*d))
    return dict(at=datetime.now(timezone.utc).isoformat(),passed=True,finite_cases=1024,
        maximum_identity_error=maximum,examples=examples,
        identity='delta=(1-s)*t*r-s*f*d; net_delta=(1-s)*t*(r-c)-s*f*(d+c)',
        assumptions='Common-prefix coupling with baseline potential outcome and unchanged ungated paths. Repair cost c is expressed in the same utility units as reward and conditional on an alarm; any heterogeneous costs require their conditional expectation. Resource-induced failures are included in r and d.',
        implication='Quoted evidence may reduce false alarms but does not establish repair probability or damage probability. Synthetic critic accuracy does not imply deployment improvement.',
        deployed_parameters_measured=False,benchmark_gain_claim=False)


if __name__=='__main__':
    out=audit();(ROOT/'artifacts/grounded_repair_advantage_math_20261011.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
