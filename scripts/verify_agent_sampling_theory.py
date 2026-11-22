"""Exact small-state identities and controlled particle experiments.

These checks concern sampling laws, not TerminalBench accuracy. No model is trained.
"""
import itertools
import json
import math
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def normalize(x):
    a = np.asarray(x, dtype=float)
    return a / a.sum()


def tilt(p, r, lam):
    r = np.asarray(r)
    return normalize(np.asarray(p) * np.exp(lam * (r - r.max())))


def kl(q, p):
    q, p = np.asarray(q), np.asarray(p)
    return float(np.sum(q[q > 0] * np.log(q[q > 0] / p[q > 0])))


def exact_checks():
    p, r, beta = np.array([.7, .2, .1]), np.array([0., .2, 1.]), .6
    target = tilt(p, r, 1 / beta)
    q = np.array([.2, .3, .5])
    logz = math.log(float(np.sum(p * np.exp(r / beta))))
    identity_error = abs(float(q @ r) - beta * kl(q, p) - beta * logz + beta * kl(q, target))
    assert identity_error < 1e-12
    # Same expected reward objective, fixed stochastic environment: jackpot vs safe.
    # Risky pays 10 with .01 probability; safe pays .2 deterministically.
    base_path = np.array([.5 * .01, .5 * .99, .5])
    rewards = np.array([10., 0., .2])
    free = tilt(base_path, rewards, 1.)
    causal_action = tilt([.5, .5], [.1, .2], 1.)
    causal_path = np.array([causal_action[0] * .01, causal_action[0] * .99, causal_action[1]])
    assert free[0] / (free[0] + free[1]) > .99
    assert abs(causal_path[0] / (causal_path[0] + causal_path[1]) - .01) < 1e-12
    # Ten distinct correct reasoning traces vs one popular wrong trace.
    traces = np.array([.06] * 10 + [.4]); correctness = np.array([1.] * 10 + [0.])
    alpha = 1.5; w = normalize(traces ** alpha)
    cov = float(w @ (correctness * np.log(traces)) - (w @ correctness) * (w @ np.log(traces)))
    fd = float((normalize(traces ** (alpha + 1e-5)) @ correctness - normalize(traces ** (alpha - 1e-5)) @ correctness) / 2e-5)
    assert abs(cov - fd) < 1e-9
    # Timeout probability depends on proposed state. An uncensored MH ratio fails.
    target2 = np.array([.5, .5]); proposal = target2.copy(); completes = np.array([1., .1])
    bad = np.array([[.95, .05], [.5, .5]])
    good = np.array([[.95, .05], [.05, .95]])
    assert np.max(np.abs(target2 @ good - target2)) < 1e-12
    assert np.max(np.abs(target2 @ bad - target2)) > .2
    success=np.array([.15,.45,.8]); estimated=np.array([.2,.5,.75]); c=math.exp(2)-1
    gain=float(normalize(1+c*estimated) @ success-success.mean())
    covariance=float(np.mean((success-success.mean())*(estimated-estimated.mean())))
    gain_identity=c*covariance/(1+c*float(estimated.mean()))
    assert abs(gain-gain_identity)<1e-12 and gain>0
    # Approximate reward error guarantee, exhaustive grid on a binary event.
    rare=.01; lam=4.; eps=.15
    lower=rare*math.exp(lam*(1-2*eps))/(1-rare+rare*math.exp(lam*(1-2*eps)))
    errors=[]
    for bad_reward in np.linspace(-eps,eps,11):
        for good_reward in np.linspace(1-eps,1+eps,11):
            value=tilt([1-rare,rare],[bad_reward,good_reward],lam)[1]
            assert value>=lower-1e-12
            errors.append(float(value))
    # One-step fixed-dynamics soft-Q approximation: exact performance gap.
    qstar=causal_action; qhat=tilt([.5,.5],[.15,.15],1.)
    def policy_objective(pi):
        return float(np.asarray(pi) @ np.array([.1,.2]))-kl(pi,[.5,.5])
    gap=policy_objective(qstar)-policy_objective(qhat)
    assert abs(gap-kl(qhat,qstar))<1e-12 and gap<=2*.05
    # Equal-class-prior classifier between a base prefix law and its success conditional.
    prefix_prior=np.array([.3,.7]); continuation_success=np.array([.8,.1])
    overall=float(prefix_prior @ continuation_success)
    positive_prefix=prefix_prior*continuation_success/overall
    classifier=positive_prefix/(positive_prefix+prefix_prior)
    recovered=overall*classifier/(1-classifier)
    assert np.max(np.abs(recovered-continuation_success))<1e-12
    levels=8;rho=.5;samples=100
    relative_variance=(1+(1-rho)/(samples*rho))**levels-1
    return dict(
        variational_identity_error=identity_error,
        stochastic_environment=dict(reference_jackpot_given_risky=.01,
            unconstrained_tilt_jackpot_given_risky=float(free[0] / (free[0] + free[1])),
            unconstrained_risky_action_mass=float(free[:2].sum()),
            causal_optimal_risky_action_mass=float(causal_action[0]),
            causal_optimal_jackpot_given_risky=float(causal_path[0] / causal_path[:2].sum()),
            unconstrained_reward=float(free @ rewards), causal_reward=float(causal_path @ rewards)),
        reasoning_multiplicity=dict(base_success=.6, power15_success=float(w @ correctness),
            power2_success=float(normalize(traces ** 2) @ correctness), derivative=cov,
            finite_difference=fd),
        timeout_censoring=dict(uncorrected_stationarity_error=float(np.max(np.abs(target2 @ bad - target2))),
            corrected_stationarity_error=float(np.max(np.abs(target2 @ good - target2))),
            uncensored_proposal=proposal.tolist(), completion_probabilities=completes.tolist()),
        one_resampling_gain=dict(success=success.tolist(),estimated=estimated.tolist(),
            actual_expected_gain=gain,covariance_identity=gain_identity,
            scope='One resampling, average reward of base-policy continuations; not best-of-N or net cost.'),
        approximate_terminal_reward_bound=dict(reference_success=rare,lambda_reward=lam,
            epsilon=eps,lower_bound=lower,exhaustive_min=min(errors),checked_assignments=len(errors)),
        causal_soft_q_bound=dict(epsilon_q=.05,horizon=1,regularized_objective_gap=gap,
            kl_identity=kl(qhat,qstar),upper_bound=.1),
        prefix_density_ratio=dict(base_success=overall,recovered_future_success=recovered.tolist(),
            scope='Positive examples must be base-policy success-conditioned prefixes, not arbitrary teacher demonstrations.'),
        multilevel_relative_variance=dict(levels=levels,rho=rho,samples_per_level=samples,
            rare_probability=rho**levels,independent_level_relative_variance=relative_variance,
            scope='Independent exact level-conditional samples; conditional sampling and mixing costs are excluded.'))


def ideal_doob_table(table, reward, lam, horizon):
    """Exact conditional E[exp(lam R)] on a deterministic finite tree."""
    psi = {s: math.exp(lam * r) for s, r in reward.items()}
    for depth in range(horizon - 1, -1, -1):
        for s in (x for x in table if len(x) == depth):
            psi[s] = sum(p * psi[s + (a,)] for a, p in enumerate(table[s]))
    proposal = {s: normalize([p * psi[s + (a,)] for a, p in enumerate(ps)]).tolist()
                for s, ps in table.items()}
    return psi, proposal


def enumerate_law(table, horizon):
    law = {(): 1.}
    for _ in range(horizon):
        law = {s + (a,): mass * p for s, mass in law.items() for a, p in enumerate(table[s])}
    return law


def smc(table, proposal, twist, reward, lam, n, seed, horizon):
    """Multinomial SMC: arbitrary positive intermediate twists; exact terminal potential.

    Resample at each step. Returned trajectory is NOT an exact finite-N sample.
    The unnormalized Z estimator is unbiased with this fixed schedule.
    """
    rng = np.random.default_rng(seed)
    states = [()] * n
    z = twist[()]
    calls = 0
    ess = []
    for depth in range(horizon):
        new, weights = [], []
        for s in states:
            a = int(rng.choice(len(proposal[s]), p=proposal[s])); t = s + (a,)
            endpoint = math.exp(lam * reward[t]) if depth + 1 == horizon else twist[t]
            weights.append(table[s][a] / proposal[s][a] * endpoint / twist[s])
            new.append(t); calls += 1
        w = np.asarray(weights); z *= float(w.mean()); normalized = normalize(w)
        ess.append(float(1 / (normalized @ normalized)))
        states = [new[i] for i in rng.choice(n, size=n, p=normalized)]
    return float(np.mean([reward[s] for s in states])), z, calls, float(np.mean(ess))


def analyze_tree(table, reward, horizon, repetitions=500):
    law = enumerate_law(table, horizon); leaves = list(law)
    p = np.array([law[s] for s in leaves]); r = np.array([reward[s] for s in leaves])
    lam = 4.; target = tilt(p, r, lam); z = float(p @ np.exp(lam * r))
    psi, doob = ideal_doob_table(table, reward, lam, horizon)
    doob_law = enumerate_law(doob, horizon)
    error = max(abs(doob_law[s] - target[i]) for i, s in enumerate(leaves))
    assert error < 1e-12
    power = normalize(p ** 1.5)
    # Deliberately inaccurate twists and full-support alternative proposals.
    bad_twist = {s: math.exp(.6 * sum(a == 0 for a in s)) for s in psi}
    bad_twist[()] = 1.
    mixed = {s: (.8 * normalize(np.asarray(ps) ** 1.5) + .2 * np.asarray(ps)).tolist()
             for s, ps in table.items()}
    correction_error = 0.
    qlaw = enumerate_law(mixed, horizon)
    for i, s in enumerate(leaves):
        product = bad_twist[()]
        for t, a in enumerate(s):
            prefix = s[:t]; nxt = s[:t+1]
            endpoint = math.exp(lam * reward[s]) if t+1 == horizon else bad_twist[nxt]
            product *= table[prefix][a] / mixed[prefix][a] * endpoint / bad_twist[prefix]
        correction_error = max(correction_error, abs(qlaw[s] * product - p[i] * math.exp(lam * r[i])))
    assert correction_error < 1e-10
    rows = []
    for name, proposal, twists in [('unguided', table, {s:1. for s in psi}),
            ('poor_twist_corrected', mixed, bad_twist), ('ideal_doob', doob, psi)]:
        for n in (2, 8, 32, 128):
            runs = np.array([smc(table, proposal, twists, reward, lam, n, 20261011+i, horizon)
                             for i in range(repetitions)])
            rows.append(dict(method=name, particles=n, repetitions=repetitions,
                mean_reward=float(runs[:,0].mean()), reward_se=float(runs[:,0].std(ddof=1)/math.sqrt(repetitions)),
                mean_z=float(runs[:,1].mean()), z_se=float(runs[:,1].std(ddof=1)/math.sqrt(repetitions)),
                generated_actions=int(n*horizon), mean_ess=float(runs[:,3].mean())))
    # Exact IS variance relative to Z^2 is chi-square(target || proposal).
    chi = float(sum(target[i]**2 / qlaw[s] for i,s in enumerate(leaves)) - 1.)
    return dict(leaves=len(leaves), horizon=horizon, reference_success=float(p@r),
        power15_success=float(power@r), reward_tilt_success=float(target@r), lambda_reward=lam,
        normalizer=z, doob_max_error=error, telescoping_mass_error=correction_error,
        proposal_chi_square=chi, asymptotic_ess_fraction=1/(1+chi), smc=rows,
        scope='Finite constrained action tree. Finite-particle normalized output is biased; Z is unbiased under the stated algorithm.')


def main():
    horizon = 4; table = {}
    for depth in range(horizon):
        for s in itertools.product(range(2), repeat=depth):
            table[s] = [.75, .25]
    reward = {s:float(all(a == 1 for a in s)) for s in itertools.product(range(2),repeat=horizon)}
    result = dict(exact_checks=exact_checks(), rare_event=analyze_tree(table,reward,horizon),
        theorem_scope='Bounded finite horizon; absolute continuity; fixed complete environment state; explicit terminal potential.')
    path=ROOT/'artifacts/agent_sampling_theory_checks_20261011.json'
    path.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(output=str(path),exact_checks=result['exact_checks'],
        rare_event={k:v for k,v in result['rare_event'].items() if k!='smc'})))


if __name__ == '__main__':
    main()
