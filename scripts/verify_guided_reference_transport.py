"""Frozen guided reference has the same local theorem, a different objective."""
import json
from itertools import product

import numpy as np

from scripts.run_research_expanded_boundary import ROOT
from scripts.verify_pairwise_policy_transport import transition, value


def trajectory_audit(rng):
    maxima=dict(log_ratio_error=0.,kl_chain_error=0.,importance_normalization_error=0.,importance_reward_error=0.)
    ess_fractions=[]
    for _ in range(64):
        h,s,a=3,3,3
        dynamics=rng.dirichlet(np.ones(s),size=(h,s,a))
        original=rng.dirichlet(np.ones(a),size=(h,s))
        guided=rng.dirichlet(np.ones(a),size=(h,s))
        reward=rng.integers(0,2,s)
        path_kl=is_normalization=is_reward=guided_reward=weight_second_moment=0.
        for path in product(range(a*s),repeat=h):
            state=0;p0=pg=1.;log_ratio=0.
            for t,code in enumerate(path):
                action,next_state=divmod(code,s)
                env=dynamics[t,state,action,next_state]
                p0*=original[t,state,action]*env
                pg*=guided[t,state,action]*env
                log_ratio+=float(np.log(guided[t,state,action]/original[t,state,action]))
                state=next_state
            maxima['log_ratio_error']=max(maxima['log_ratio_error'],abs(float(np.log(pg/p0))-log_ratio))
            w=pg/p0
            path_kl+=pg*log_ratio
            is_normalization+=p0*w
            is_reward+=p0*w*reward[state]
            guided_reward+=pg*reward[state]
            weight_second_moment+=p0*w*w
        occupancy=np.array([1.,0.,0.]);chain_kl=0.
        for t in range(h):
            local=np.sum(guided[t]*np.log(guided[t]/original[t]),axis=1)
            chain_kl+=float(occupancy@local)
            occupancy=np.einsum('s,sa,sak->k',occupancy,guided[t],dynamics[t])
        maxima['kl_chain_error']=max(maxima['kl_chain_error'],abs(path_kl-chain_kl))
        maxima['importance_normalization_error']=max(maxima['importance_normalization_error'],abs(is_normalization-1.))
        maxima['importance_reward_error']=max(maxima['importance_reward_error'],abs(is_reward-guided_reward))
        ess_fractions.append(1/weight_second_moment)
    assert max(maxima.values())<1e-12
    return dict(stochastic_mdps=64,paths_per_mdp=729,maximum_errors=maxima,
        population_weight_ess_fraction_minimum_median_maximum=np.quantile(ess_fractions,[0,.5,1]).tolist(),
        importance_scope='Exact finite-law IS with known policy probabilities and identical environment. '
            'Population ESS fraction is a weight-concentration diagnostic, not realized finite-sample ESS or a benchmark estimate.')


def main():
    rng=np.random.default_rng(2026101115)
    maximum_neutral_error=maximum_objective_identity_error=0.
    minimum_gain=1.
    for _ in range(1024):
        p0=rng.dirichlet(np.ones(7));pg=rng.dirichlet(np.ones(7));qg=rng.random(7)
        scale=float(rng.uniform(.1,8))
        kernel=transition(pg,pg,scale*(qg[None,:]-qg[:,None]),protected=[6])
        gain=float((pg@kernel-pg)@qg)
        minimum_gain=min(minimum_gain,gain)
        neutral=transition(pg,pg,np.zeros((7,7)),protected=[6])
        maximum_neutral_error=max(maximum_neutral_error,float(abs(pg@neutral-pg).max()))
        memory_log_ratio=np.log(pg)-np.log(p0)
        def normalize(logits):
            w=np.exp(logits-logits.max());return w/w.sum()
        guide_target=normalize(np.log(pg)+scale*qg)
        original_target=normalize(np.log(p0)+memory_log_ratio+scale*qg)
        maximum_objective_identity_error=max(maximum_objective_identity_error,
            float(abs(guide_target-original_target).max()))
    minimum_causal_gain=1.
    for _ in range(128):
        h,s,a=4,5,7
        dynamics=rng.dirichlet(np.ones(s),size=(h,s,a))
        guided=rng.dirichlet(np.ones(a),size=(h,s));terminal=rng.integers(0,2,s)
        prior_value=value(guided,dynamics,terminal);new=np.zeros_like(guided)
        for t in range(h):
            continuation=np.einsum('sak,k->sa',dynamics[t],prior_value[t+1])
            for state in range(s):
                g=4*(continuation[state][None,:]-continuation[state][:,None])
                new[t,state]=guided[t,state]@transition(guided[t,state],guided[t,state],g)
        minimum_causal_gain=min(minimum_causal_gain,float((value(new,dynamics,terminal)-prior_value).min()))
    original=np.array([.9,.1]);guided=np.array([.1,.9]);reward=np.array([1.,0.])
    improved=guided@transition(guided,guided,4*(reward[None,:]-reward[:,None]))
    counterexample=dict(original_reward=float(original@reward),guided_reward=float(guided@reward),
        improved_guided_reward=float(improved@reward))
    assert counterexample['guided_reward']<counterexample['improved_guided_reward']<counterexample['original_reward']
    assert max(maximum_neutral_error,maximum_objective_identity_error)<1e-12
    assert min(minimum_gain,minimum_causal_gain)>-1e-12
    out=dict(passed=True,distributions=1024,stochastic_mdps=128,
        maximum_neutral_error=maximum_neutral_error,maximum_objective_identity_error=maximum_objective_identity_error,
        minimum_oracle_one_update_gain=minimum_gain,minimum_oracle_causal_value_gain=minimum_causal_gain,
        guided_vs_original_counterexample=counterexample,
        trajectory_distribution_audit=trajectory_audit(rng),
        density_cancellation='q=p_g on the same native prefix at T=1; density factor is one.',
        target_relation='p_g exp(lambda Q_g) = p_0 exp(log(p_g/p_0)+lambda Q_g), up to normalization.',
        scope='Improvement is conditional on true guided-policy continuation ranking and excludes search costs. '
            'No guarantee p_g improves original p_0 and no arbitrary-RL-optimal-distribution equivalence. '
            'General pair preference need not have a global scalar potential.',benchmark_gain_claim=False)
    path=ROOT/'artifacts/guided_reference_transport_math_20261011.json'
    path.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))


if __name__=='__main__':
    main()
