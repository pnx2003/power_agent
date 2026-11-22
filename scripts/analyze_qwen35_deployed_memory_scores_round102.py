"""Paired, task-clustered analysis of the completed context-alignment follow-up."""
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

ROOT = Path('/cpfs01/pnx/power_agent')
EVALUATION = ROOT / 'artifacts/qwen35_deployed_memory_score_evaluation_round102_20261014.json'
OUTPUT = ROOT / 'artifacts/qwen35_deployed_memory_score_analysis_round102_20261014.json'


def main():
    evaluation = json.loads(EVALUATION.read_text())
    if evaluation['phase'] != 'terminal':
        raise RuntimeError('Wait for the registered follow-up to finish')
    protocol = json.loads(Path(evaluation['protocol']).read_text())
    original = json.loads(Path(protocol['original_evaluation']).read_text())
    previous = {r['record_index']: r for r in original['result_records']}
    rows = evaluation['result_records']
    assert [r['record_index'] for r in rows] == protocol['fixed_score_record_indices']
    new = [r for r in rows if r['score_source'] == 'new_deployed_example_score']
    reused = [r for r in rows if r['score_source'] == 'reused_identical_formatted_examples']
    assert len(new) == evaluation['returned_score_requests'] == evaluation['submitted_score_requests']
    assert [r['record_index'] for r in new] == protocol['new_score_record_indices']
    assert [r['record_index'] for r in reused] == protocol['reused_identical_example_indices']
    assert sum(r['prompt_tokens'] for r in new) == evaluation['known_physical_input_tokens']
    assert evaluation['physical_output_tokens'] == 0
    assert all(r['rerun_label'] == previous[r['record_index']]['rerun_label'] for r in rows)

    labels = np.array([r['rerun_label'] for r in rows], dtype=int)
    groups = np.array([r['task'] for r in rows])
    deployed = np.array([r['B'] for r in rows])
    strict = np.array([previous[r['record_index']]['B'] for r in rows])
    auc_deployed, auc_strict = roc_auc_score(labels, deployed), roc_auc_score(labels, strict)
    balanced_deployed = balanced_accuracy_score(labels, deployed >= .5)
    balanced_strict = balanced_accuracy_score(labels, strict >= .5)
    assert np.isclose(auc_deployed, evaluation['AUC'])
    assert np.isclose(balanced_deployed, evaluation['balanced_accuracy_at_0_5'])
    task_indices = [np.flatnonzero(groups == task) for task in np.unique(groups)]
    rng = np.random.RandomState(20261099)
    boot = []
    for _ in range(2000):
        selected = rng.randint(len(task_indices), size=len(task_indices))
        index = np.concatenate([task_indices[i] for i in selected])
        y = labels[index]
        if len(np.unique(y)) != 2:
            continue
        full_auc = roc_auc_score(y, deployed[index])
        strict_auc = roc_auc_score(y, strict[index])
        full_balanced = balanced_accuracy_score(y, deployed[index] >= .5)
        strict_balanced = balanced_accuracy_score(y, strict[index] >= .5)
        boot.append([full_auc, full_balanced, full_auc - strict_auc, full_balanced - strict_balanced])
    interval = np.percentile(boot, [2.5, 97.5], axis=0)
    changed = np.array([r['score_source'] == 'new_deployed_example_score' for r in rows])
    deltas = deployed[changed] - strict[changed]

    def within_task_ranking(values):
        credit, pairs, mixed_tasks = 0., 0, 0
        for index in task_indices:
            positive = values[index][labels[index] == 1]
            negative = values[index][labels[index] == 0]
            if not len(positive) or not len(negative):
                continue
            comparison = positive[:, None] - negative[None, :]
            mixed_tasks += 1
            pairs += comparison.size
            credit += np.sum(comparison > 0) + .5 * np.sum(comparison == 0)
        return dict(mixed_label_tasks=mixed_tasks, positive_negative_pairs=pairs,
            pair_weighted_AUC=float(credit / pairs) if pairs else None)

    result = dict(
        at=datetime.now(timezone.utc).isoformat(), evaluation=str(EVALUATION),
        original_evaluation=str(protocol['original_evaluation']),
        original_registered_records=protocol['original_registered_records'],
        scored_records=len(rows), tasks=len(task_indices), positive_records=int(labels.sum()),
        negative_records=int((labels == 0).sum()), skipped_no_experience_records=len(protocol['skipped_no_experience_indices']),
        reused_identical_input_scores=len(reused), actual_new_score_requests=len(new),
        known_new_physical_input_tokens=evaluation['known_physical_input_tokens'],
        physical_output_tokens=0, analysis_model_calls=0,
        deployed_examples_AUC=float(auc_deployed), strict_holdout_AUC=float(auc_strict),
        paired_AUC_difference=float(auc_deployed - auc_strict),
        deployed_balanced_accuracy_at_0_5=float(balanced_deployed),
        strict_balanced_accuracy_at_0_5=float(balanced_strict),
        confusion_at_0_5=dict(TP=int(np.sum((deployed >= .5) & (labels == 1))),
            FN=int(np.sum((deployed < .5) & (labels == 1))),
            FP=int(np.sum((deployed >= .5) & (labels == 0))),
            TN=int(np.sum((deployed < .5) & (labels == 0)))),
        changed_example_scores=dict(mean_delta=float(deltas.mean()),
            median_absolute_delta=float(np.median(np.abs(deltas))),
            increased=int(np.sum(deltas > 0)), decreased=int(np.sum(deltas < 0)),
            unchanged=int(np.sum(deltas == 0))),
        posthoc_within_task_rankings=dict(deployed=within_task_ranking(deployed),
            strict=within_task_ranking(strict),
            scope='Same-task records can have different public states; these are not same-state counterfactual action comparisons.'),
        posthoc_paired_task_cluster_bootstrap=dict(seed=20261099, requested_replicates=2000,
            two_class_replicates=len(boot), deployed_AUC_95_percent_interval=interval[:, 0].tolist(),
            deployed_balanced_accuracy_95_percent_interval=interval[:, 1].tolist(),
            AUC_difference_95_percent_interval=interval[:, 2].tolist(),
            balanced_accuracy_difference_95_percent_interval=interval[:, 3].tolist(),
            scope='Resample whole tasks with both score variants paired; exploratory with nine negative records. Reused scores are existing observations, not repeat measurements.'),
        independence_scope=protocol['independence_scope'], label_scope=protocol['label_scope'],
        benchmark_gain_claim=False, deployed_method_modified=False,
    )
    OUTPUT.write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
