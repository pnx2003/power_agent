"""Exact finite MDP density identity and an early-only RL imitation counterexample."""
from fractions import Fraction as F
import json
from pathlib import Path


def main():
    # Both policies see the same stochastic environment, but differ in how
    # frequently they visit its states and how well they finish each route.
    head0 = [F(9,10),F(1,10)]
    head1 = [F(1,10),F(9,10)]
    environment = [[F(9,10),F(1,10)],[F(1,10),F(9,10)]]
    tail0 = [[F(9,10),F(1,10)],[F(99,100),F(1,100)]]
    tail1 = [[F(9,10),F(1,10)],[F(1,10),F(9,10)]]
    law0,law1,hybrid = [],[],[]
    ratio_errors = []
    weighted_mass = F(0)
    weighted_reward = F(0)
    for a in range(2):
        for s in range(2):
            for b in range(2):
                reward = int(b == s)
                p0 = head0[a]*environment[a][s]*tail0[s][b]
                p1 = head1[a]*environment[a][s]*tail1[s][b]
                ph = head1[a]*environment[a][s]*tail0[s][b]
                weight = head1[a]/head0[a]*tail1[s][b]/tail0[s][b]
                ratio_errors.append(p1/p0-weight)
                weighted_mass += p0*weight
                weighted_reward += p0*weight*reward
                law0.append((p0,reward));law1.append((p1,reward));hybrid.append((ph,reward))
    value = lambda law: sum((p*y for p,y in law),F(0))
    v0,v1,vh = map(value,[law0,law1,hybrid])
    assert all(error == 0 for error in ratio_errors)
    assert weighted_mass == 1 and weighted_reward == v1
    assert v1 > v0 and vh < v0
    visit0 = [sum(head0[a]*environment[a][s]for a in range(2))for s in range(2)]
    visit1 = [sum(head1[a]*environment[a][s]for a in range(2))for s in range(2)]
    assert visit0 != visit1
    report = dict(passed=True,model_GPU_API_VM_calls=0,
        exact_path_density_ratio_error=0,importance_weight_normalizer=str(weighted_mass),
        initial_policy_success=float(v0),RL_policy_success=float(v1),
        RL_first_action_then_original_policy_success=float(vh),
        exact_values=[str(v)for v in(v0,v1,vh)],
        original_state_visitation=[float(p)for p in visit0],
        RL_state_visitation=[float(p)for p in visit1],
        environment_transition_changed=False,
        conclusion='Same-context policy ratios identify policy changes, and their product identifies the full fixed-environment path-density ratio. Replacing one action with a better full-policy teacher action can worsen success when the original continuation is retained.',
        actor_transfer_limit='Current35B times a9Bteacher/base ratio is a different target. It is not the9BRL policy, nor a proven improvement of the35B continuation.',
        missing_historical_facts='Exact generating/forced token mask, stop law, matching initialweights and tokenizer must be established before converting rescored teacher strings into original-policy likelihood claims.',
        rare_action_bound='A selector choosing among M+1 independent original-policy candidates hits a fixed good-action set with probability at most 1-(1-p)^(M+1), regardless of scoring; p is original-policy mass of that set, not an observed benchmark score.')
    path=Path('artifacts/same_context_policy_ratio_math_round32_20261012.json')
    path.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(path=str(path),base=float(v0),RL=float(v1),partial_imitation=float(vh))))


if __name__=='__main__':main()
