import math

from power_agent.hard_guided_pairwise_action_transport import HardGuidedPairwiseActionTransport


def test_hard_rule_accepts_higher_preference_rejects_lower_and_proposes_on_tie():
    actor=object.__new__(HardGuidedPairwiseActionTransport)
    actor._pair_preference_scale=1.
    for p,expected in [(.1,False),(.499999,False),(.5,True),(.500001,True),(.9,True)]:
        ratio=actor._pair_preference_log_ratio(p)
        assert math.isfinite(ratio)
        for u in [1e-300,.001,.5,.999999]:
            assert (math.log(u)<min(0.,ratio)) == expected


def test_zero_exponent_is_neutral_even_with_nonuniform_pair_preference():
    actor=object.__new__(HardGuidedPairwiseActionTransport)
    actor._pair_preference_scale=0.
    assert all(actor._pair_preference_log_ratio(p)==0. for p in [.001,.5,.999])
