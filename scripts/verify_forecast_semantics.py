"""A confidence in 'likely success' does not identify predictive success Q."""
import json
from pathlib import Path
import numpy as np


def selected_value(q,proxy,lam=4.):
    p=np.array([.5,.5]);h=1+np.expm1(lam)*proxy;k=np.eye(2)
    for i,j in [(0,1),(1,0)]:k[i,j]=p[j]*min(1.,h[j]/h[i]);k[i,i]-=k[i,j]
    return float((p@k)@q)


def main():
    # A known 0.51-success process is certainly "likely success". B has
    # latent success chance 0.9 with belief 0.9, otherwise chance 0.1.
    # The likely-success classification confidence orders A above B;
    # predictive success orders B above A.
    predictive=np.array([.51,.9*.9+.1*.1]);classification=np.array([1.,.9])
    base=float(predictive.mean());wrong=selected_value(predictive,classification)
    correct=selected_value(predictive,predictive)
    assert wrong<base<correct
    # The same classification confidence is compatible with arbitrary
    # deterministic predictive chances in (0.5,1].
    compatible=[.5001,.6,.8,.9999]
    assert all(float(p>.5)==1. for p in compatible)
    out=dict(predictive_success=predictive.tolist(),likely_success_classifier_confidence=classification.tolist(),
        base_success=base,classifier_tilt_success=wrong,predictive_oracle_tilt_success=correct,
        classification_probability_identifies_predictive_q=False,
        interpretation='This exact probabilistic counterexample separates classification '
            'confidence from posterior predictive success. It does not assert that LM token '
            'probabilities implement this Bayesian classifier, or that numerical verbal '
            'forecasts are calibrated. Both need actual validation.',benchmark_gain_claim=False)
    path=Path('/cpfs01/pnx/power_agent/artifacts/forecast_semantics_math_20261011.json')
    path.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))


if __name__=='__main__':main()
