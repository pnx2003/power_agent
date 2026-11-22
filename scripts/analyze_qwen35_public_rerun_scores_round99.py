"""Analyze the completed fixed public-rerun diagnostic, without model calls."""
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score, roc_auc_score


ROOT = Path('/cpfs01/pnx/power_agent')
EVALUATION = ROOT / 'artifacts/qwen35_public_rerun_scorer_evaluation_round99_20261014.json'
OUTPUT = ROOT / 'artifacts/qwen35_public_rerun_scorer_analysis_round99_20261014.json'


def main():
    evaluation = json.loads(EVALUATION.read_text())
    if evaluation['phase'] != 'terminal':
        raise RuntimeError('Wait for the registered evaluation to finish')
    protocol = json.loads(Path(evaluation['protocol']).read_text())
    records = evaluation['result_records']
    unavailable = set(evaluation['unavailable_case_records'])
    expected = protocol['held_out_record_indices']
    assert unavailable.issubset(expected)
    assert [r['record_index'] for r in records] == [i for i in expected if i not in unavailable]
    assert evaluation['submitted_score_requests'] == evaluation['returned_score_requests'] == len(records)
    assert sum(r['prompt_tokens'] for r in records) == evaluation['known_physical_input_tokens']
    assert evaluation['physical_output_tokens'] == 0
    source_records = [r for r in json.loads(Path(protocol['data']).read_text())['records']
                      if r['rerun_verified'] is not None]
    missing = [dict(record_index=i, task=source_records[i]['task'],
                    rerun_label=source_records[i]['rerun_verified']) for i in expected if i in unavailable]

    labels = np.array([r['rerun_label'] for r in records], dtype=int)
    scores = np.array([r['B'] for r in records])
    groups = np.array([r['task'] for r in records])
    predictions = scores >= .5
    auc = float(roc_auc_score(labels, scores))
    balanced = float(balanced_accuracy_score(labels, predictions))
    assert np.isclose(auc, evaluation['AUC'])
    assert np.isclose(balanced, evaluation['balanced_accuracy_at_0_5'])

    unique_groups = np.unique(groups)
    task_indices = [np.flatnonzero(groups == task) for task in unique_groups]
    rng = np.random.RandomState(20261099)
    bootstrap = []
    for _ in range(2000):
        selected = rng.randint(len(task_indices), size=len(task_indices))
        indices = np.concatenate([task_indices[i] for i in selected])
        if len(np.unique(labels[indices])) != 2:
            continue
        bootstrap.append([roc_auc_score(labels[indices], scores[indices]),
                          balanced_accuracy_score(labels[indices], predictions[indices])])
    intervals = np.percentile(bootstrap, [2.5, 97.5], axis=0)

    within_task_credit, within_task_pairs, mixed_tasks = 0., 0, 0
    for indices in task_indices:
        positive = scores[indices][labels[indices] == 1]
        negative = scores[indices][labels[indices] == 0]
        if not len(positive) or not len(negative):
            continue
        mixed_tasks += 1
        comparisons = positive[:, None] - negative[None, :]
        within_task_credit += np.sum(comparisons > 0) + .5 * np.sum(comparisons == 0)
        within_task_pairs += comparisons.size

    result = dict(
        at=datetime.now(timezone.utc).isoformat(), evaluation=str(EVALUATION),
        registered_records=len(expected), scored_records=len(records),
        coverage_fraction=len(records) / len(expected), unavailable_case_records=missing,
        coverage_scope='Scoring metrics cover records with retrieved training examples; skipped records receive no invented score.',
        tasks=len(unique_groups), positive_records=int(labels.sum()),
        negative_records=int((labels == 0).sum()), AUC=auc,
        balanced_accuracy_at_0_5=balanced,
        confusion_at_0_5=dict(TP=int(np.sum(predictions & (labels == 1))),
            FN=int(np.sum(~predictions & (labels == 1))),
            FP=int(np.sum(predictions & (labels == 0))),
            TN=int(np.sum(~predictions & (labels == 0)))),
        mean_B_for_positive=float(scores[labels == 1].mean()),
        mean_B_for_negative=float(scores[labels == 0].mean()),
        constant_positive_accuracy=float(labels.mean()), constant_positive_balanced_accuracy=.5,
        posthoc_task_cluster_bootstrap=dict(seed=20261099, requested_replicates=2000,
            two_class_replicates=len(bootstrap), AUC_95_percent_interval=intervals[:, 0].tolist(),
            balanced_accuracy_95_percent_interval=intervals[:, 1].tolist(),
            scope='Resample whole held-out tasks; percentile intervals are exploratory with only nine negative records.'),
        posthoc_within_task_ranking=dict(mixed_label_tasks=mixed_tasks,
            positive_negative_pairs=within_task_pairs,
            pair_weighted_AUC=float(within_task_credit / within_task_pairs) if within_task_pairs else None),
        known_physical_input_tokens=evaluation['known_physical_input_tokens'],
        physical_output_tokens=0, analysis_model_calls=0,
        score_interpretation='Error-directed compatibility score, not a calibrated recovery probability.',
        label_scope=protocol['label_scope'], benchmark_gain_claim=False,
        deployed_method_modified=False,
    )
    OUTPUT.write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
