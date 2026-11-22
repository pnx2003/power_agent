import math

import pytest

from power_agent.context_contrast_round145 import contrast_scores,contrast_target
from power_agent.full_support_value_math_round138 import conditional_update

def test_identical_views_recover_original_policy_and_normalizers_cancel():
    p=[.7,.2,.1];weak=[math.log(x) for x in p]
    assert contrast_scores(p,weak)==pytest.approx([0.,0.,0.])
    scores=contrast_scores(p,[-3.,-2.,-1.])
    assert scores==pytest.approx(contrast_scores(p,[97.,98.,99.]))
    q=conditional_update(p,scores,1.,'exponential')['guided_conditional']
    assert max(b/a for a,b in zip(p,q))<=math.exp(4)
    assert q[0]>p[0]

def test_stopping_mass_is_unchanged_in_full_support_contrast():
    scores,target=contrast_target([.6,.3,.1],[-3.,-2.,-1.],[11,12,248044])
    assert sum(target)==pytest.approx(1.) and target[2]==.1
    assert target[0]>.6 and target[1]<.3 and scores[2]==0.
