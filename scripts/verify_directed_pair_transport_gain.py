"""Population checks for directed pairs and collection/deployment transport."""
import json
from pathlib import Path
import numpy as np


def verify():
    rng = np.random.default_rng(2026101121)
    grades = np.array([0., .25, .5, 1.])
    checks = []
    for case in range(256):
        weights = rng.dirichlet(np.ones(6))
        deployment_weights = rng.dirichlet(np.ones(6))
        feature_tv = .5*np.abs(weights-deployment_weights).sum()
        # W includes observed candidate roles, actual public histories/resources.
        # No swap symmetry or independent terminal labels is imposed.
        joint = rng.dirichlet(np.ones(16), size=6).reshape(6, 4, 4)
        shifted = rng.dirichlet(np.ones(16), size=6).reshape(6, 4, 4)
        mixing = rng.uniform(0, .45, size=6)
        deployed = (1-mixing[:, None, None])*joint + mixing[:, None, None]*shifted
        difference = grades[None, :]-grades[:, None]
        u = np.sum(joint*np.maximum(difference, 0), axis=(1, 2))
        v = np.sum(joint*np.maximum(-difference, 0), axis=(1, 2))
        delta = u-v
        oracle_gain = weights @ np.maximum(delta, 0)
        full_reference = rng.uniform(0, 1, size=6)
        qx = np.sum(deployed*grades[None, :, None], axis=(1, 2))
        qy = np.sum(deployed*grades[None, None, :], axis=(1, 2))
        px = joint.sum(axis=2)
        py = joint.sum(axis=1)
        dx = deployed.sum(axis=2)
        dy = deployed.sum(axis=1)
        tvx = .5*np.abs(px-dx).sum(axis=1)
        tvy = .5*np.abs(py-dy).sum(axis=1)
        # Reward is a measurable bounded statistic of a full causal trajectory.
        # These finite reward marginals exhibit the TV inequality; a native
        # trajectory-law TV upper bound would imply the same bound by projection.
        assert np.all(np.abs(qx-(px @ grades)) <= tvx+1e-12)
        assert np.all(np.abs(qy-(py @ grades)) <= tvy+1e-12)
        opportunity = weights @ (full_reference-qx)
        deployment_primary = deployment_weights @ qx
        deployment_full = deployment_weights @ full_reference
        collection_primary = weights @ (px @ grades)
        for scale in (0., .25, 1., 3., 10., 50.):
            f = rng.normal(size=6)*scale
            choose = (f >= 0).astype(float)
            loss = u*np.logaddexp(0, -f)+v*np.logaddexp(0, f)
            eta = u/(u+v)
            optimum = -u*np.log(eta)-v*np.log1p(-eta)
            excess = weights @ (loss-optimum)
            risk_bound = np.sqrt(max(0., 2*(weights @ (u+v))*excess))
            directed_gain = weights @ (choose*delta)
            regret = oracle_gain-directed_gain
            assert regret <= risk_bound+1e-12
            selected = weights @ ((1-choose)*qx+choose*qy)
            primary = weights @ qx
            actual_gain = selected-primary
            assert abs(actual_gain-weights @ (choose*(qy-qx))) < 1e-12
            transport_bound = weights @ (choose*(tvx+tvy))
            net = selected-weights @ full_reference
            lower = oracle_gain-risk_bound-transport_bound-opportunity
            assert net >= lower-1e-12
            deployed_selected = deployment_weights @ ((1-choose)*qx+choose*qy)
            deployed_net = deployed_selected-deployment_full
            # In addition to conditional tail-law transport, the observable W
            # marginal may shift. A*delta is in[-1,1], selected reward in[0,1].
            directed_lower = (oracle_gain-risk_bound-transport_bound-2*feature_tv
                -(deployment_full-deployment_primary))
            selected_transport = weights @ ((1-choose)*tvx+choose*tvy)
            selected_lower = (oracle_gain-risk_bound-selected_transport-feature_tv
                -(deployment_full-collection_primary))
            assert deployed_net >= directed_lower-1e-12
            assert deployed_net >= selected_lower-1e-12
            checks.append(dict(case=case,scale=scale,oracle_collected_paid_gain=float(oracle_gain),
                collected_directed_gain=float(directed_gain),risk_regret_bound=float(risk_bound),
                chosen_branch_transport_bound=float(transport_bound),
                full_reference_opportunity_difference=float(opportunity),
                actual_net_gain=float(net),net_gain_lower_bound=float(lower),
                W_marginal_TV=float(feature_tv),deployment_net_after_W_shift=float(deployed_net),
                shifted_directed_gain_lower_bound=float(directed_lower),
                shifted_selected_reward_lower_bound=float(selected_lower)))

    # Conditional-tail equality is insufficient when feature marginals differ.
    wc=np.array([.9,.1]);wd=np.array([.1,.9])
    qx=np.array([.1,.4]);qy=np.array([.9,.2]);choice=np.array([1.,0.])
    g=float(wc @ np.maximum(qy-qx,0));full=.5
    true=float(wd @ ((1-choice)*qx+choice*qy))-full
    wrong=g-(full-float(wd @ qx))
    tau=.5*float(np.abs(wc-wd).sum())
    corrected_directed=wrong-2*tau
    corrected_selected=g-(full-float(wc @ qx))-tau
    assert true < wrong and true >= max(corrected_directed,corrected_selected)-1e-12

    result = dict(passed=True,nonexchangeable_joint_laws=256,score_checks=len(checks),
        identity='For observed W and a pre-tail decision A(W), paid deployment gain over primary is E[A(W)(QY_deploy(W)-QX_deploy(W))]; exchangeability and independent paired outcomes are not required.',
        learning='Collected T=RY-RX and abs(T)-weighted logistic risk identify the collected conditional mean difference. G*=E[max(E[T|W],0)]. Hard threshold A=1[f>=0] has ranking regret <=sqrt(2 E|T| excessrisk); this is not a sigmoid or MH acceptance regret certificate.',
        net_bound_same_W_marginal='V_selected_deploy - V_full_reference >= G*_collected - sqrt(2 E|T| excessrisk) - E_col[A(epsilonX+epsilonY)] - (V_full_reference-V_primary_paid_deploy). Requires the same W marginal.',
        net_bound_shifted_W='Directed gain route subtracts2*TV(mu_col,mu_deploy). Selected reward route: net>=G*_collected-sqrt(2 E_col|T| excessrisk)-E_col[(1-A)epsilonX+A epsilonY]-TV(mu_col,mu_deploy)-(V_full_reference_deploy-V_primary_paid_collected).',
        W_shift_counterexample=dict(collected_oracle_gain=g,conditional_tail_transport=0.,logistic_regret=0.,actual_net_gain=true,
            invalid_bound_omitting_W_shift=wrong,W_TV=tau,corrected_directed_lower=corrected_directed,corrected_selected_lower=corrected_selected),
        practical_limits=['W is observable after paid heads and before tail; no terminal outputs/labels enter the selector.',
            'A pre-Y compute gate cannot use W containing Y; its net target is different.',
            'The logistic risk certificate here is for hard-threshold selection, not stochastic sigmoid selection or MH acceptance; zero excess risk need not make a randomized selector hard-oracle optimal.',
            'Paired labels may be correlated and role-directed; do not silently invoke exchangeable gain identities.',
            'W is defined at the native pre-tool hook: initial public prefix, raw complete heads, actual head costs/budget/roles/seeds/elapsed. Observations from executing heads are excluded unless deployment also pays and executes them.',
            'Concurrent dual-tail collection can alter inference queue/latency, deadline and environment histories relative to one-tail deployment, including W marginals of other tasks. Native matching does not prove epsilon=0 or W_TV=0.',
            'There is no measured native trajectory TV bound, fitted scorer, excess-risk estimate, full compatible reference, or positive benchmark guarantee in this artifact.',
            'Finite laws are exact population computations, not sample generalization. Missing pairs keep planned weights and require explicit coverage/intervals.'],
        actor_calls=0,VM_calls=0,rows=checks)
    path=Path('artifacts/directed_pair_transport_gain_math_20261011.json')
    path.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='rows'}))


if __name__ == '__main__':
    verify()
