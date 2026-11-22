"""Finite identities/limits of scorer-free paid-head and preselected-guide arms."""
import json
from fractions import Fraction as F
from pathlib import Path

ROOT=Path('/cpfs01/pnx/power_agent')


def main():
    validity=[]
    for v0,v1 in((0,0),(0,1),(1,0),(1,1)):
        a=v0*v1
        b=F(v0+v1,2)
        assert b-a==F(int(v0!=v1),2)
        validity.append(dict(complete_heads=[v0,v1],two_head_pair_available=a,
            capped_preselected_head_available=float(b),difference=float(b-a)))
    limit=8192;heads=[1200,1800]
    a_tail=limit-sum(heads)
    b_tails=[limit-h for h in heads]
    assert b_tails[0]-a_tail==heads[1]and b_tails[1]-a_tail==heads[0]
    # A larger maximum continuation allowance alone is not a reward ordering.
    resource_examples=[]
    for a_quality,b_quality in((1,0),(0,1)):
        neutral=F(a_quality)
        preselected=F(b_quality)
        resource_examples.append(dict(neutral_tail_tokens=a_tail,preselected_tail_tokens=b_tails,
            neutral_expected_reward=float(neutral),preselected_expected_reward=float(preselected),
            reward_difference=float(preselected-neutral)))
    mixture=[]
    for mu0,mu1 in((F(9,10),F(1,10)),(F(1,10),F(9,10)),(F(1,2),F(1,2))):
        b=(mu0+mu1)/2
        mixture.append(dict(primary_mean=float(mu0),secondary_mean=float(mu1),
            preselected_uniform_mean=float(b),gain_vs_primary=float(b-mu0)))
    assert mixture[0]['gain_vs_primary']==-.4 and mixture[1]['gain_vs_primary']==.4
    prep=json.loads((ROOT/'artifacts/single_guide_preselected_q36_prepare_round29_20261012.json').read_text())
    assert [r['role']for r in prep['rows']]==[1,1,0,0,1,1,1,0]
    source_audit=json.loads((ROOT/'artifacts/actual_MH_neutral_decision_audit_round28_20261012.json').read_text())
    assert source_audit['models']['Q36']['critic_changed_selected_indices']==0
    result=dict(passed=True,actor_API_VM_calls=0,validity_identity=validity,
        validity_identity_scope='Same finite hypothetical capped head pair; prechosen uniform index. No independence/exchangeability needed. Real B_uncapped lacks the4096 head cap, so this is a distinction rather than its exact deployed value law.',
        resource_identity=dict(limit=limit,heads=heads,neutral_tail=a_tail,preselected_tails=b_tails,
            exact_refund_of_unused_head_on_coupled_complete_heads=True),
        resource_identity_scope='Arithmetic ceilings on a common complete head realization. Does not assert real independently sampled pools/timing match, reward monotonicity or smaller total paid spend.',
        larger_budget_reward_counterexamples=resource_examples,
        unconditional_uncapped_seed_mixture=mixture,
        mixture_identity='E[Y_B]=(mu_fullguide_seed0+mu_fullguide_seed1)/2 when index is uniform and chosen independently before generation. Gain vs primary=(mu1-mu0)/2; no guaranteed sign.',
        fixed_realization_scope='Eight old task assignments are deterministic after the original public-group seed draw. They are not eight freshly randomized assignments or independent new heldout tasks.',
        selected_roles=[r['role']for r in prep['rows']],reused_primary_guides=3,new_secondary_guides=5,
        critic_changes_actual_saved_Q36_decisions=0,original_scorer_free_A_reward_not_observed=True,
        B_source_policy_unchanged=True,no_fullbudget_gain_theorem=True,no_global_RL_distribution_claim=True)
    output=ROOT/'artifacts/neutral_vs_preselected_budget_math_round29_20261012.json'
    output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(artifact=str(output),passed=True,actor_API_VM_calls=0)))


if __name__=='__main__':main()
