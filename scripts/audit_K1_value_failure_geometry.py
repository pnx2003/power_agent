"""Descriptive geometry of already frozen K1 vectors and saved LOO predictions.

No model fit, encoder call, actor, label rewrite or heldout read. Public vector
geometry is computed before joining the previously observed training outcomes.
"""
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path('/cpfs01/pnx/power_agent')
K1 = ROOT / 'artifacts/public_K1_semantic_Q_round26_20261012'
HEAD = ROOT / 'artifacts/paired_head_embeddings_round25_final_20261012'
OUT = ROOT / 'artifacts/public_K1_value_failure_geometry_round26_20261012.json'


def lines(path):
    return [json.loads(x) for x in path.read_text().splitlines() if x]


def cosine(a, b):
    n = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / n) if n > 1e-12 else None


def geometry(pairs):
    centers = np.array([v.mean(axis=0) for v in pairs])
    differences = np.array([v[1] - v[0] for v in pairs])
    # Two equally weighted branches per task: total scatter = 2*center scatter
    # + within scatter. Count centers twice for the actual 2n row decomposition.
    between = float(2 * np.sum((centers - centers.mean(axis=0)) ** 2))
    # For two vectors, sum of squared deviations from own task center is ||d||²/2.
    within = float(np.sum(differences ** 2) / 2)
    u, s, _ = np.linalg.svd(centers - centers.mean(axis=0), full_matrices=False)
    del u
    return dict(task_center_scatter=between, within_task_branch_scatter=within,
                between_over_within=between / within if within else None,
                between_fraction_total_scatter=between / (between + within),
                task_center_singular_values=s.tolist(),
                task_center_cosines=[[cosine(a, b) for b in centers] for a in centers],
                branch_difference_norms=np.linalg.norm(differences, axis=1).tolist(),
                within_pair_cosines=[cosine(v[0], v[1]) for v in pairs])


def main():
    features = lines(K1 / 'input_features.jsonl')
    vectors = np.load(K1 / 'K1_embeddings.npy').astype(np.float64)
    heads = lines(HEAD / 'input_features.jsonl')
    headvectors = np.load(HEAD / 'head_embeddings.npy').astype(np.float64)
    assert vectors.shape == (60, 2560) and headvectors.shape == (30, 2, 2560)
    assert np.isfinite(vectors).all() and np.isfinite(headvectors).all()
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5)
    assert np.allclose(np.linalg.norm(headvectors, axis=2), 1, atol=1e-5)
    headmap = {r['feature_id']: headvectors[i] for i, r in enumerate(heads)}
    pairs = defaultdict(dict)
    for i, row in enumerate(features):
        key = row['model'], row['resource_stratum'], row['task']
        pairs[key][row['branch_role']] = (row, vectors[i])
    assert len(pairs) == 30 and all(set(x) == {0, 1} for x in pairs.values())
    public_groups = defaultdict(list)
    for (model, stratum, task), roles in sorted(pairs.items()):
        parent = roles[0][0]['parent_pair_feature_id']
        assert parent == roles[1][0]['parent_pair_feature_id'] and parent in headmap
        public_groups[model, stratum].append((task, np.array([roles[r][1] for r in [0, 1]]), headmap[parent]))
    report = dict(at=datetime.now(timezone.utc).isoformat(), model_fit=False,
                  encoder_calls=0, actor_calls=0, heldout_read=False,
                  chronology='Post-development descriptive audit; not independent validation.',
                  inputs=dict(K1=str(K1), initial_head=str(HEAD)),
                  definitions=dict(center='m_t=(e_t0+e_t1)/2',
                                   difference='d_t=e_success-e_failure for observed mixed outcomes only',
                                   public_scatter='2 sum_t ||m_t-mean(m)||² versus sum_t ||e_t1-e_t0||²/2; these add exactly to total branch-vector scatter'),
                  public_geometry=[], outcome_join=[])
    # Everything above and below this point's public geometry uses no labels.
    for (model, stratum), entries in public_groups.items():
        report['public_geometry'].append(dict(model=model, stratum=stratum,
            tasks=[x[0] for x in entries], K1=geometry([x[1] for x in entries]),
            initial_head=geometry([x[2] for x in entries])))
    report['public_geometry_complete_before_saved_outcome_join'] = True
    fit = json.loads((K1 / 'fit_report.json').read_text())
    predmap = {(r['model'], r['stratum'], r['task']): r for r in fit['predictions']}
    for (model, stratum), entries in public_groups.items():
        mixed, ties = [], []
        for task, v, h in entries:
            pred = predmap[model, stratum, task]
            branches = {b['role']: b for b in pred['branches']}
            y = [branches[r]['actual_official_reward'] for r in [0, 1]]
            if y[0] == y[1]:
                ties.append(dict(task=task, outcomes=y))
                continue
            success = int(y[1] > y[0])
            failure = 1 - success
            d, dh = v[success] - v[failure], h[success] - h[failure]
            margin = branches[success]['own_logit_potential'] - branches[failure]['own_logit_potential']
            mixed.append(dict(task=task, outcomes=y, success_role=success,
                success_minus_failure_K1_norm=float(np.linalg.norm(d)),
                success_minus_failure_head_norm=float(np.linalg.norm(dh)),
                head_to_K1_success_direction_cosine=cosine(d, dh),
                saved_LOO_success_minus_failure_logit=margin,
                saved_LOO_selected_success=pred['selected_reward'] == 1,
                actual_training_tasks=pred['training_tasks'],
                K1_direction=d, head_direction=dh))
        comparison = []
        for i, a in enumerate(mixed):
            for b in mixed[i + 1:]:
                comparison.append(dict(tasks=[a['task'], b['task']],
                    K1_success_direction_dot=float(a['K1_direction'] @ b['K1_direction']),
                    K1_success_direction_cosine=cosine(a['K1_direction'], b['K1_direction']),
                    head_success_direction_dot=float(a['head_direction'] @ b['head_direction']),
                    head_success_direction_cosine=cosine(a['head_direction'], b['head_direction'])))
        mixedtasks = {r['task'] for r in mixed}
        for row in mixed:
            row['other_mixed_outcome_training_tasks'] = sorted(mixedtasks.intersection(row['actual_training_tasks']))
            # Exact BCE descent-direction decomposition at the actual solver's
            # zero initialization, embedding coordinates only. No optimization.
            tied_gradient = np.zeros(vectors.shape[1])
            contrast_gradient = np.zeros(vectors.shape[1])
            for task, v, _ in entries:
                if task not in row['actual_training_tasks']:
                    continue
                b = {x['role']: x for x in predmap[model, stratum, task]['branches']}
                y0, y1 = b[0]['actual_official_reward'], b[1]['actual_official_reward']
                if y0 == y1:
                    tied_gradient += ((y0 - .5) * v[0] + (y1 - .5) * v[1]) / 16
                else:
                    contrast_gradient += ((y0 - .5) * v[0] + (y1 - .5) * v[1]) / 16
            d = row['K1_direction']
            row['zero_initialization_BCE_embedding_descent'] = dict(
                tied_task_norm=float(np.linalg.norm(tied_gradient)),
                other_contrast_task_norm=float(np.linalg.norm(contrast_gradient)),
                tied_over_contrast_norm=float(np.linalg.norm(tied_gradient) / np.linalg.norm(contrast_gradient)),
                tied_task_projection_on_heldout_success=float(tied_gradient @ d),
                other_contrast_projection_on_heldout_success=float(contrast_gradient @ d),
                total_projection_on_heldout_success=float((tied_gradient + contrast_gradient) @ d),
                note='Exact initial BCE embedding gradient algebra at theta=0, not final fitted gradient, update simulation or refit; common intercept/budget omitted.')
            del row['K1_direction'], row['head_direction']
        report['outcome_join'].append(dict(model=model, stratum=stratum,
            observed_tasks=len(entries), mixed_outcome_tasks=len(mixed),
            tied_tasks=ties, contrasts=mixed, cross_task_contrast_geometry=comparison))
    report['mathematical_interpretation'] = [
        'For a linear scalar logit theta.e+a, a pair margin is theta.(e1-e0); its task-common center and common budget coordinate cancel at prediction.',
        'The scalar BCE training objective does not cancel centers: tied (0,0)/(1,1) tasks contribute difficulty gradients; with only two mixed tasks, each contrast held-out fold has only one directly informative other task.',
        'At theta=0 the embedding descent from a task is (1/16)[2(mean(y)-.5)m + (y1-y0)(e1-e0)/2]; ties act entirely through task centers. The actual existing solver initializes at zero. This decomposition does not attribute final optimization results.',
        'Negative contrast cosine is compatible with competing transfer directions but does not prove impossibility: non-collinear directions can both have positive projection onto a suitable theta.',
        'Stored test logits are enough to establish wrong signed margins, not to recover theta, per-example training gradients or a causal attribution to center scatter.',
        'Each outcome is one noisy realized rollout; observed success-minus-failure is not a population-Q gradient.',
        'Initial-head and K1 encoders use the same frozen weights but different renderers. Head includes guide/context and reasoning; K1 includes instruction, executed commands, observations and resources. Their direction change is not a controlled feedback-only ablation.',
        'High-stratum tasks all tie, so better scalar calibration there does not identify within-task action ranking.',
    ]
    OUT.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps(dict(output=str(OUT), groups=[dict(model=x['model'], stratum=x['stratum'],
        mixed=x['mixed_outcome_tasks'], contrasts=x['cross_task_contrast_geometry']) for x in report['outcome_join']])))


if __name__ == '__main__':
    main()
