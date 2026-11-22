"""Exact finite response-prefix bridge and one-step committor-MH gain."""
from fractions import Fraction as F
from datetime import datetime, timezone
import json
from pathlib import Path


def run():
    prefix_q = [F(4, 5), F(1, 5)]
    conditional_tails = [[F(1, 10), F(9, 10)], [F(1, 10), F(9, 10)]]
    reward = [[F(1), F(0)], [F(0), F(1)]]
    value = [sum(p*r for p, r in zip(tail, outcomes, strict=True)) for tail, outcomes in zip(conditional_tails, reward, strict=True)]
    mu = sum(p*v for p, v in zip(prefix_q, value, strict=True))
    variance = sum(p*(v-mu)**2 for p, v in zip(prefix_q, value, strict=True))
    target_prefix = [p*v/mu for p, v in zip(prefix_q, value, strict=True)]
    acceptance = [[min(F(1), value[j]/value[i]) for j in range(2)] for i in range(2)]
    transition = [[prefix_q[j]*acceptance[i][j] for j in range(2)] for i in range(2)]
    for i in range(2):
        transition[i][i] += F(1)-sum(transition[i])
    stationary = [sum(target_prefix[i]*transition[i][j] for i in range(2)) for j in range(2)]
    one_step = [sum(prefix_q[i]*transition[i][j] for i in range(2)) for j in range(2)]
    baseline_full = [prefix_q[i]*conditional_tails[i][j] for i in range(2) for j in range(2)]
    target_full = [target_prefix[i]*conditional_tails[i][j] for i in range(2) for j in range(2)]
    bridge_full = [baseline_full[2*i+j]*value[i]/mu for i in range(2) for j in range(2)]
    one_reward = sum(p*v for p, v in zip(one_step, value, strict=True))
    stationary_reward = sum(p*v for p, v in zip(target_prefix, value, strict=True))
    pair_gain = sum(prefix_q[i]*prefix_q[j]*(value[j]-value[i])**2/max(value[i],value[j]) for i in range(2) for j in range(2))/2
    assert stationary == target_prefix and target_full == bridge_full
    assert stationary_reward-mu == variance/mu
    assert one_reward-mu == pair_gain and pair_gain >= variance
    assert one_step != target_prefix
    # Exhaustive finite one-step identity including zero-valued prefixes.
    checks = 0
    for p in [F(1, 10), F(1, 2), F(9, 10)]:
        q = [p, 1-p]
        for v0 in [F(0), F(1, 10), F(1, 2), F(1)]:
            for v1 in [F(0), F(1, 10), F(1, 2), F(1)]:
                v = [v0, v1]
                def alpha(i, j):
                    return F(1) if v[i] == 0 else min(F(1), v[j]/v[i])
                actual = sum(q[i]*q[j]*alpha(i,j)*(v[j]-v[i]) for i in range(2) for j in range(2))
                formula = sum(q[i]*q[j]*(v[j]-v[i])**2/max(v[i],v[j]) if max(v[i],v[j]) else F(0) for i in range(2) for j in range(2))/2
                mean = sum(q[i]*v[i] for i in range(2))
                var = sum(q[i]*(v[i]-mean)**2 for i in range(2))
                assert actual == formula and actual >= var
                checks += 1
    def numbers(values):
        return [dict(exact=str(x), value=float(x)) for x in values]
    r = dict(at=datetime.now(timezone.utc).isoformat(), passed=True,
        toy_prefix_q=numbers(prefix_q), toy_fixed_current_continuation_success_values=numbers(value),
        baseline_success=float(mu), one_step_success=float(one_reward), stationary_success=float(stationary_reward),
        baseline_full_response_law=numbers(baseline_full), stationary_full_response_law=numbers(target_full),
        prefix_stationary_law=numbers(target_prefix), one_step_prefix_law=numbers(one_step),
        prefix_value_variance=float(variance), one_step_gain=float(pair_gain), exhaustive_finite_cases=checks,
        theorem=dict(assumptions='Fixed observed history, identical frozen current q on stopping-time prefixes up to L with shared stop/mask law, original q conditional tail, same current continuation/environment and fixed common resource contract, exact scalar success committor Q_mu(x) in [0,1]. These assumptions are not yet empirically established for the proposed agent adapter.',
            prefix='g_L(y) partitions a complete response into its <=L generated prefix, absorbing actual early termination; q_L(x)=sum_(y:g_L(y)=x) q(y).',
            stationary_target='pi_L(x)=q_L(x) Q_mu(x) / E_q[Q_mu]; defined when positive expected success.',
            unchanged_conditional_tail='pi_response(y)=q(y) Q_mu(g_L(y)) / E_q[Q_mu], because q(y)=q_L(x) q(y|x). No unchosen tools or environment transitions execute.',
            independent_MH='alpha(x,z)=min(1,Q_mu(z)/Q_mu(x)); zero-current to positive accepts, equal zero may self-loop or accept without reward change.',
            one_step_from_q_gain='(1/2) E_(x,z~q_L)[(Q_mu(z)-Q_mu(x))^2/max(Q_mu(x),Q_mu(z))] >= Var_q(Q_mu), 0/0 contribution defined0.',
            stationary_gain='E_pi[Q_mu]-E_q[Q_mu]=Var_q(Q_mu)/E_q[Q_mu]. One step is generally not stationary.',
            approximation='For a positive scalar estimated p(x), stationary reward gain is Cov_q(Q_mu,p)/E_q[p]. Uniform additive error<=epsilon gives Cov>=Var(Q_mu)-epsilon E|Q_mu-EQ_mu| >= Var(Q_mu)-epsilon sqrt(Var(Q_mu)). Conditional positive gain requires sufficient approximation quality; source ranking AUC is insufficient.',
            real_budget='The gain is relative to the same paid common continuation resource law. Subtract unmeasured baseline-versus-paid continuation opportunity loss C to assess full 8192/absolute510+90 fairness; no claim C is zero/nonnegative.',
            pair_judge_scope='A presented-pair winner is not a fixed scalar committor, so neither global prefix invariant target nor nonnegative true-value gain follows for the current pair judge.',
            RL_scope='This is a restricted-prefix local current-continuation success tilt, not unrestricted soft Bellman Q_star nor full trajectory success-conditioned/environment-reweighted law.',
            first_token_scope='R34 first-token TV changes include generic reasoning opening words and formatting; they motivate a cheap prefix sampling experiment but establish no semantic strategy or reward improvement.'),
        real_actor_API_VM_GPU_download_fit_calls=0,
        implementation_status='Native prefix interception and fee/continuation coordinator still being designed; no prefix actor experiment launched.')
    path = Path('/cpfs01/pnx/power_agent/artifacts/prefix_committor_mh_conditional_math_round36_20261012.json')
    path.write_text(json.dumps(r, indent=2) + '\n')
    print(json.dumps(dict(passed=True, baseline=float(mu), one_step=float(one_reward), stationary=float(stationary_reward), finite_checks=checks, report=str(path))))


if __name__ == '__main__':
    run()
