"""Exact finite correction of the external paid-selector argument; no fitting."""
from fractions import Fraction as F
import json
from pathlib import Path

ROOT = Path('/cpfs01/pnx/power_agent')


def review():
    # Six binary-outcome atoms implement four independent fair signal states.
    # Conditional mixed-state success of the LOW-signal head is exactly 2/5.
    atoms = [((0, 0), (0, 0), F(1, 4)),
             ((0, 1), (0, 0), F(3, 20)),
             ((0, 1), (1, 0), F(1, 10)),
             ((1, 0), (0, 0), F(3, 20)),
             ((1, 0), (0, 1), F(1, 10)),
             ((1, 1), (1, 1), F(1, 4))]
    assert sum(weight for _, _, weight in atoms) == 1
    joint = {(signals, outcomes): weight for signals, outcomes, weight in atoms}
    assert all(joint[(m[::-1], y[::-1])] == weight for (m, y), weight in joint.items())
    mass = lambda predicate: sum((w for m, y, w in atoms if predicate(m, y)), F(0))
    mu = {}
    marginal = {}
    for m0 in (0, 1):
        for m1 in (0, 1):
            signals = (m0, m1)
            probability = mass(lambda m, y: m == signals)
            assert probability == F(1, 4)  # Independent fair signals.
            mu[signals] = [mass(lambda m, y: m == signals and y[i] == 1)/probability
                           for i in (0, 1)]
    for i in (0, 1):
        marginal[i] = [mass(lambda m, y: m[i] == level and y[i] == 1)/
                       mass(lambda m, y: m[i] == level) for level in (0, 1)]
        assert marginal[i] == [F(1, 5), F(1, 2)]
    choose = lambda m: int(m[1] > m[0])  # Fixed primary tie; ties have equal mu.
    selected = sum(w*y[choose(m)] for m, y, w in atoms)
    uniform = sum(w*F(y[0]+y[1], 2) for m, y, w in atoms)
    full_information_gain = sum(F(1, 4)*(choose(m)-F(1, 2))*(q[1]-q[0])
                                for m, q in mu.items())
    discord = mass(lambda m, y: m[0] != m[1])
    invalid_marginal_formula = discord*F(1, 2)*(F(1, 2)-F(1, 5))
    proxy_gain = sum(F(1, 4)*(choose(m)-F(1, 2))*(
        marginal[1][m[1]]-marginal[0][m[0]]) for m in mu)
    residual = sum(F(1, 4)*(choose(m)-F(1, 2))*(q[1]-q[0]-(
        marginal[1][m[1]]-marginal[0][m[0]])) for m, q in mu.items())
    assert selected == F(1, 4) and uniform == F(7, 20)
    assert selected-uniform == full_information_gain == F(-1, 10)
    assert invalid_marginal_formula == proxy_gain == F(3, 40)
    assert residual == F(-7, 40) and proxy_gain+residual == full_information_gain

    # A compact tie-only failure: independent fair public Z determines outcomes
    # (Y0,Y1)=(Z,1-Z); adaptive phi selects the zero-outcome head on signal ties.
    tie_selected = F(0)
    for m0 in (0, 1):
        for m1 in (0, 1):
            for z in (0, 1):
                y = (z, 1-z)
                selected_index = (int(m1 > m0) if m0 != m1 else z)
                tie_selected += F(1, 8)*y[selected_index]
    assert tie_selected == F(1, 4)

    evidence_path = ROOT/'artifacts/paired_midpoint_committed_native_evidence_round26_20261012.json'
    evidence = json.loads(evidence_path.read_text())
    factual = []
    for row in evidence['rows']:
        b = 8192-sum(row['heads'])-sum(row['actual_bridge_costs'])
        assert b == row['bMid']
        assert [s['remaining'] for s in row['mid_commit_resource_states']] == [b, b]
        factual.append(dict(model=row['role'], head_costs=row['heads'],
                            bridge_costs=row['actual_bridge_costs'], common_bMid=b,
                            both_head_remaining=[b, b],
                            collector_M_is_bridge_quota=row['M']))
    external_path = ROOT/'artifacts/claude_round26_paid_selector_opus_20261012.json'
    external = json.loads(external_path.read_text())
    report = dict(
        scope='Independent correction of existing selection identity; no new signal, controller policy, fit, VM, or actor.',
        reviewed_external_response=str(external_path),
        full_information_setup=[
            'F is all public information actually used by the selector before its tail: task/context, both complete states/history, both signals, phi, costs, common remaining tokens/time/resources, and selector coin if already drawn.',
            'Y_i is the binary potential outcome of continuing candidate i under the SAME paid resource state and frozen continuation law. It must be well-defined and consistent with execution; loser discarded means no postselection loser interference.',
            'For deterministic or F-measurable A, mu_i=E[Y_i|F]. U is a fresh uniform index independent of F and the potential tail outcomes, defining the same-paid-state reference.',
            'If F is taken before the selector coin, pi_i=P(A=i|F) and the pi formulation additionally requires that selector randomization not change/correlate with potential tail noise conditional on F. Otherwise include the coin in F. No independence or exchangeability of heads is needed.'
        ],
        exact_identities=dict(
            conditional='E[Y_A-Y_U|F]=(1{A=1}-1/2)*(mu_1-mu_0)',
            precoin_exogenous_randomization='G_paid=E[(pi_1(F)-1/2)*(mu_1(F)-mu_0(F))]',
            high_signal_rule_with_adaptive_phi_ties='G_paid=(1/2)E[1_discord*(M_1-M_0)*(mu_1-mu_0)] + E[1_tie*(pi_1-1/2)*(mu_1-mu_0)]',
            marginal_projection_residual='For g_i=p_{M_i}(b), G_paid=E[(pi_1-1/2)*(g_1-g_0)] + E[(pi_1-1/2)*((mu_1-g_1)-(mu_0-g_0))]. Own-M marginal calibration only centers residuals in own-M sigma fields; selector weight is generally not measurable there.',
            full_budget_baseline='V_selected-V_full = G_paid - C, where C=V_full-V_uniform_paid is SIGNED. This is a decomposition, not a gain guarantee.'),
        repaired_special_case=dict(
            sufficient_assumption='Full-information contrast calibration: mu_1(F)-mu_0(F)=p_{M_1}(b(F))-p_{M_0}(b(F)) almost surely. Full individual calibration mu_i(F)=p_{M_i}(b(F)) is stronger and also sufficient.',
            identity='G_paid=(1/2)E[1{M_0!=M_1}*(p_1(b(F))-p_0(b(F)))]',
            sign='Nonnegative only if this conditional contrast has the stated sign on discordant states; ties contribute zero under contrast calibration.',
            variable_budget='Keep b(F) and its gap inside the expectation. Factor into P(discord)*gap/2 only for a constant gap; otherwise the exact factor is P(discord)*E[gap|discord]/2 when P(discord)>0.',
            independence_exchangeability='No signal independence or head exchangeability is required for this repaired uniform-reference identity. Symmetry of head costs alone does not establish symmetry of outcomes/signals.',
            ties='Without full contrast calibration, equal M does not imply equal mu after observing phi/task/other signal; phi tie selection can add positive or negative gain.'),
        counterexample=dict(
            common_budget_constant=True, future_outcomes_can_be_defined_budget_independent=True,
            independent_fair_signals=True, exchangeable_joint_signals_and_outcomes=True,
            marginal_success_given_own_M={'0':.2,'1':.5},
            conditional_rows=[dict(M=list(m), probability=.25, mu=[float(q) for q in mu[m]],
                                   selected_index=choose(m)) for m in sorted(mu)],
            atoms=[dict(M=list(m),Y=list(y),probability=float(w)) for m,y,w in atoms],
            selected_success=float(selected), uniform_paid_success=float(uniform),
            correct_full_information_gain=float(full_information_gain),
            incorrect_Claude_marginal_gain=float(invalid_marginal_formula),
            selector_weighted_calibration_residual=float(residual),
            exact_fraction_check=dict(selected=str(selected),reference=str(uniform),gain=str(full_information_gain),
                                      marginal_formula=str(invalid_marginal_formula),residual=str(residual))),
        adaptive_phi_tie_check=dict(
            construction='M0,M1,Z are independent fair bits; Y0=Z,Y1=1-Z. Phi reveals Z and selects the zero-success candidate on equal-M states; on discordant states choose the higher M.',
            own_M_calibration='For both candidates p0=p1=1/2; marginal calibration and independent signals hold.',
            selected_success=float(tie_selected), uniform_paid_success=.5,
            full_information_gain=-.25, invalid_zero_tie_gain_claim=0,
            mechanism='After conditioning on public phi/Z, tied M has unequal mu. The tie term is -1/2 on half the states.'),
        opportunity_sign=dict(
            source='scripts/verify_cost_conditioned_pair_gain.py',
            finite_source_assumption='Its slopes are explicitly sampled positive and its full-head law uses the same marginal. opportunity_loss>=0 is verified for that constructed monotone family, not arbitrary tool policies.',
            nonnegative_conditions='Need a valid comparison coupling/matched head-context distribution and genuine resource monotonicity of the actual continuation success law; an optimal value with nested feasible policies and optional extra work is monotone, but the fixed full-guide actor is not that optimum.',
            minimal_failure='A fixed actor with the correct file at a short cutoff can overwrite/delete it when given extra budget: V_uniform_paid=1, V_full=0, hence C=-1. Extra budget alone gives no sign guarantee.',
            head_law_caution='Uncapped full-guide first heads, capped complete-pair conditioning, seed laws, task sampling and time resources must be matched; nominal frozen-guide identity alone does not supply a common head marginal.'),
        actual_data_corrections=dict(
            evidence_source=str(evidence_path), paired_resource_rows=factual,
            labels='The cited C19 [0,1] are final official outcomes, not an already observed public midpoint signal. They cannot be renamed M or used by an online selector.',
            resource_error='4722 is common Q35 bMid for BOTH heads; 2084 is common Q36 bMid for BOTH heads, not the two Q35 head budgets.',
            data_status='Actual public midpoint binary signal is not established by these final labels; root is separately extracting public pre-tail histories.',
            empirical_zero='Observed discordance fraction qhat=0 only gives zero observed signal-rule discordance contribution in that finite sample, not population P(discord)=0; adaptive phi ties can still contribute.',
            significance='No universal three-discordant-task threshold. Sixteen branch observations from eight task groups are not IID independent tasks; budget/task/selector dependence and sampling design determine what inference is justified.',
            next_action='Define and freeze a public signal from the preserved pre-tail/K4 histories, record any new test/tool/scorer costs, and evaluate within-task/model/common-resource ordering on development groups. Declare posthoc definition if chosen after final labels. Do not invent a binary midpoint label or pooled-calibration/full-budget gain certificate.'),
        external_cost=dict(gateway_reported_USD=external['total_cost_usd'], gateway_reported_USD_rounded=.19214,
                           actual_invoice_USD_known=False, new_external_requests=0),
        verification=dict(exact_Fraction_atoms_passed=True, actual_bMid_arithmetic_passed=True,
                          controller_source_edited=False, VM_calls=0, actor_calls=0,
                          model_calls=0, heldout_or_official_verifier_files_opened=False))
    output = ROOT/'artifacts/round26_public_signal_selection_independent_review_20261012.json'
    output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(report=str(output), exact_counterexample_passed=True,
        actual_gain=float(full_information_gain), wrong_marginal_gain=float(invalid_marginal_formula),
        gateway_reported_USD=external['total_cost_usd'], invoice_unknown=True)))


if __name__ == '__main__':
    review()
