from scripts.analyze_exploration_controls_round370 import binary_pair


def test_only_common_valid_tasks_enter_the_denominator_and_zero_is_retained():
    result=binary_pair({'zero':0,'win':1,'left_only':1},{'zero':0,'win':0,'right_only':1})
    assert result['paired_units']==2 and result['tasks']==['win','zero']
    assert result['left_passed']==1 and result['right_passed']==0
    assert result['delta_pp']==50 and result['wins']==1 and result['losses']==0


def test_five_discordant_wins_are_still_weak_evidence_and_empty_subsets_are_unknown():
    left={str(i):1 for i in range(5)}
    right={str(i):0 for i in range(5)}
    assert binary_pair(left,right)['exact_two_sided_p_unadjusted']==.0625
    result=binary_pair(left,right,subset=['unobserved'])
    assert result['paired_units']==0 and result['delta_pp'] is None
    assert result['exact_two_sided_p_unadjusted'] is None
