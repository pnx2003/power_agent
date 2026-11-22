"""CPU algebra proof with explicit full vectors and a noncontiguous ID mask."""
from datetime import datetime,timezone
import json
import math
from pathlib import Path
import numpy as np
from scripts.full_vocab_next_token_math_round34 import full_metrics,logsoftmax64,nonoperative_ids


def main():
    p=np.array([.8,.2]);q=np.array([.4,.6])
    actual=full_metrics(np.log(p).astype(np.float32),np.log(q).astype(np.float32),1,[],{'end':1})
    # Reference the probabilities of the STORED FP32 logits, not unrounded inputs.
    lp=logsoftmax64(np.log(p).astype(np.float32));lq=logsoftmax64(np.log(q).astype(np.float32))
    pp=np.exp(lp);qq=np.exp(lq);mm=(pp+qq)/2
    direct=dict(KL_initial_to_RL=sum(float(a)*math.log(float(a/b))for a,b in zip(pp,qq)),
        KL_RL_to_initial=sum(float(b)*math.log(float(b/a))for a,b in zip(pp,qq)),
        Jensen_Shannon=(sum(float(a)*math.log(float(a/m))for a,m in zip(pp,mm))+
            sum(float(b)*math.log(float(b/m))for b,m in zip(qq,mm)))/2,
        total_variation=sum(abs(float(a-b))for a,b in zip(pp,qq))/2)
    error=max(abs(actual[key]-value)for key,value in direct.items());assert error<1e-14
    same=full_metrics(np.array([1000.,999.,-1000.],np.float32),np.array([1000.,999.,-1000.],np.float32),0,[],{})
    assert same['KL_initial_to_RL']==same['KL_RL_to_initial']==same['Jensen_Shannon']==same['total_variation']==0
    unmapped=nonoperative_ids(9,[0,1,3,7],[5]);assert unmapped==[2,4,6,8]
    mask=full_metrics(np.zeros(9,np.float32),np.zeros(9,np.float32),3,unmapped,{'im_end':7})
    assert abs(mask['nonoperative_mass_initial']-4/9)<1e-15
    target=Path('/cpfs01/pnx/power_agent/artifacts/full_vocab_next_token_CPU_math_round34_20261012.json')
    target.write_text(json.dumps(dict(at=datetime.now(timezone.utc).isoformat(),passed=True,CPU_numpy_only=True,
        max_direct_formula_error=error,finite_raw_FP32_vectors_FP64_normalization=True,
        identical_distribution_metrics_zero=True,large_logit_stability=True,
        noncontiguous_nonoperative_ID_mask_verified=True,actual_toy_metrics=actual,
        model_GPU_API_VM_fit_calls=0,scope='All-vocabulary numerical conditional distribution metrics, no trajectory or gain proof'),indent=2)+'\n')
    print(json.dumps(dict(artifact=str(target),passed=True,max_error=error,model_calls=0)))


if __name__=='__main__':main()
