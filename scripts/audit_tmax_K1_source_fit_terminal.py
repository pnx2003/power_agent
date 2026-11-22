"""Independent readback of the one fixed fit; never fit, encode or deploy."""
import json
import math
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

ROOT = Path('/cpfs01/pnx/power_agent')
OUT = ROOT / 'artifacts/tmax_K1_source_density_round27_20261012'


def main():
    fit = json.loads((OUT / 'fit_manifest.json').read_text())
    prospective = OUT / 'protocol.json'
    plan = json.loads(prospective.read_text())
    parameters = np.load(OUT / 'frozen_source_potential.npz')
    assert set(parameters.files) == {'theta', 'beta'}
    theta, beta = parameters['theta'], float(parameters['beta'])
    assert theta.shape == (2560,) and np.isfinite(theta).all() and math.isfinite(beta)
    features = [json.loads(s) for s in (OUT / 'public_first_head_features.jsonl').read_text().splitlines()]
    sources = [json.loads(s) for s in (OUT / 'source_labels_not_rewards.jsonl').read_text().splitlines()]
    vectors = np.load(OUT / 'all_head_embeddings.npy')
    potentials = vectors.astype(np.float64) @ theta + beta
    predictions = [json.loads(s) for s in (OUT / 'fixed_source_potential_predictions.jsonl').read_text().splitlines()]
    assert len(features) == len(predictions) == 6629
    assert all(f['feature_id'] == p['feature_id'] for f, p in zip(features, predictions))
    prediction_error = float(np.max(np.abs(potentials - np.array([p['public_source_potential'] for p in predictions]))))
    assert prediction_error < 1e-12
    groups, weight = defaultdict(list), defaultdict(lambda: [0., 0.])
    for source in sources:
        weight[source['feature_id']][source['source_class']] += source['weight']
    for i, feature in enumerate(features):
        groups[feature['task']].append(i)
    metrics = []
    reported = {r['task']: r for r in fit['task_metrics']}
    for task, indices in groups.items():
        score = potentials[indices]
        w = np.array([weight[features[i]['feature_id']] for i in indices])
        # Independent direct cross-product, including the positive/all overlap.
        comparison = (score[:, None] > score[None, :]).astype(float)
        comparison += .5 * (score[:, None] == score[None, :])
        auc = float((w[:, 1, None] * w[None, :, 0] * comparison).sum() / (w[:, 1].sum() * w[:, 0].sum()))
        assert abs(auc - reported[task]['source_AUC']) < 1e-12
        metrics.append(dict(task=task, split=features[indices[0]]['split'],
                            distinguishable=reported[task]['empirical_source_head_distinguishable'], auc=auc))
    validation = [r for r in metrics if r['split'] == 'source_validation' and r['distinguishable']]
    gate_auc = float(np.mean([r['auc'] for r in validation]))
    assert len(validation) == 52 and fit['optimizer_success']
    assert plan['at'] < fit['started_at']
    nuisance = json.loads((OUT / 'training_task_intercepts_audit_only.json').read_text())
    report = dict(at=datetime.now(timezone.utc).isoformat(), fit_pid=fit['pid'],
                  optimizer_terminal=True, optimizer_seconds=fit['optimizer_seconds'], iterations=fit['iterations'],
                  optimizer_gradient_max_abs=fit['gradient_max_abs'], parameter_fields=parameters.files,
                  theta_norm=float(np.linalg.norm(theta)), beta=beta,
                  task_nuisance_count=len(nuisance), nuisance_sum=float(sum(nuisance.values())),
                  task_nuisance_deployed=False, direct_cross_product_AUC_recomputed_tasks=len(metrics),
                  saved_potential_max_abs_error=prediction_error, summaries=fit['summaries'],
                  gate=dict(prospective_protocol=str(prospective), frozen_before_fit=True,
                            condition='52 distinguishable validation-task macro source AUC > .5',
                            actual=gate_auc, passed=gate_auc > .5,
                            deployment_passed=False, exploratory_source_validation_previously_seen=True,
                            disposition='Exploratory screen only; no deployment/actor without separate root-reviewed independent next8 validation. No sign flip/refit/search.'),
                  unit_embedding_Barker_bound=dict(kappa=1, maximal_pair_potential_difference=2*float(np.linalg.norm(theta)),
                            max_abs_probability_departure_from_half=.5*math.tanh(float(np.linalg.norm(theta))),
                            assumption='Both inputs are L2-unit vectors and use the frozen theta; beta and task constants cancel.',
                            interpretation='A magnitude bound only; not evidence that small norm caused below-chance source validation.'),
                  source_labels_are_not_rewards=True, unknown_nonmember_outcomes_not_relabelled=True,
                  parameters_deployed=False, actor_calls=0, encoder_calls=0, fits=0)
    (OUT / 'terminal_independent_readback.json').write_text(json.dumps(report, indent=2) + '\n')
    (OUT / 'no_deploy_gate.json').write_text(json.dumps(report['gate'], indent=2) + '\n')
    print(json.dumps(dict(gate=report['gate'], bound=report['unit_embedding_Barker_bound'], fit_pid=fit['pid'])))


if __name__ == '__main__':
    main()
