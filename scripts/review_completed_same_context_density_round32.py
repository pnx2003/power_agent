"""Independent final CPU score/alignment/bootstrap review; never rerun models."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import numpy as np

from scripts.review_same_context_headers_round32 import inspect_public_ids

ROOT = Path('/cpfs01/pnx/power_agent')
FIRST = ROOT / 'artifacts/rl_published_pair_token_diagnostic_dtype_readback_round32_20261012'
SECOND = ROOT / 'artifacts/rl_published_pair_token_diagnostic_RL500_serialization_refill1_round32_20261012'


def identity(row): return row['fragment'], row['member'], row['record_index']


def main():
    manifest = json.loads((SECOND / 'manifest.json').read_text())
    inputs = [json.loads(line) for line in Path(manifest['public_inputs']).open()]
    actual = {}
    numeric = {}
    for role, directory in (('published_start', FIRST), ('RL500', SECOND)):
        forward = json.loads((directory / (role + '_forward_manifest.json')).read_text())
        assert forward['phase'] == 'completed_one_role_same_context_scoring' and forward['completed_rows'] == 64
        rows = [json.loads(line) for line in (directory / (role + '_conditional_token_scores.jsonl')).open()]
        actual[role] = {identity(row): row for row in rows}
        assert len(rows) == len(actual[role]) == 64
        zeros = Counter(); zero_ids = Counter(); values = []
        for row in rows:
            for token in row['token_logprobs']:
                value = token['logprob']; assert np.isfinite(value) and value <= 0
                values.append(value)
                if value == 0:
                    zeros[token['segment']] += 1; zero_ids[token['token_id']] += 1
        numeric[role] = dict(tokens=len(values), all_finite_nonpositive=True, exact_zero_tokens=sum(zeros.values()),
            zeros_by_segment=dict(zeros), most_common_zero_token_IDs=zero_ids.most_common(8),
            actual_language_and_head_dtypes=forward['actual_language_and_head_dtype_counts'],
            keep_FP32_modules=forward['actual_model_keep_in_fp32_modules'], keep_FP32_strict=forward['actual_model_keep_in_fp32_modules_strict'])
    task_values = defaultdict(lambda: defaultdict(list)); steps = Counter(); fragments = Counter()
    contexts = []; term_errors = []
    for row in inputs:
        key = identity(row); first, second = actual['published_start'][key], actual['RL500'][key]
        signature = [(t['position'], t['token_id'], t['segment']) for t in row['selected_fourth_tokens']]
        ids = row['input_ids']; assert max(ids) < 248077
        for score in (first, second):
            assert [(t['position'], t['token_id'], t['segment']) for t in score['token_logprobs']] == signature
            assert score['causal_input_tokens'] == len(ids) and score['actual_public_feedback4_in_input'] is False
            assert score['exported_step'] == row['exported_step']
            assert score['target_predictor_law'] == 'target t from hidden[t-1]'
            assert all(t['position'] >= 1 and ids[t['position']] == t['token_id'] for t in score['token_logprobs'])
        diffs = np.asarray([b['logprob'] - a['logprob'] for a, b in zip(first['token_logprobs'], second['token_logprobs'], strict=True)])
        task_values['all_selected'][row['canonical_group']].append(float(np.mean(diffs)))
        for name in sorted({t['segment'] for t in first['token_logprobs']}):
            selected = np.asarray([t['segment'] == name for t in first['token_logprobs']])
            task_values[name][row['canonical_group']].append(float(np.mean(diffs[selected])))
        endings = second['termination_alternative_logprobs']
        for token in endings:
            actual_end = next(t['logprob'] for t in second['token_logprobs'] if t['position'] == token['position'])
            term_errors.append(abs(actual_end - token['im_end_logprob']))
        contexts.append(len(ids)); steps[row['exported_step']] += 1; fragments[row['fragment']] += 1
    root_report = json.loads((SECOND / 'paired_density_descriptive_readback.json').read_text())
    assert root_report['complete'] and root_report['paired_rows'] == 64
    summaries = {}; max_error = 0.
    for name, groups in sorted(task_values.items()):
        ordered = sorted(groups); assert len(ordered) == 16
        if name == 'all_selected':
            assert all(len(values) == 4 for values in groups.values())
        means = np.asarray([np.mean(groups[group]) for group in ordered])
        # Independently form 2000 equally sampled whole-task replicates.
        rng = np.random.default_rng(2026103203)
        weights = rng.integers(0, 16, size=(2000, 16))
        samples = np.asarray([sum(means[index] for index in sample) / 16 for sample in weights])
        mean, interval = float(sum(means) / 16), np.quantile(samples, [.025, .975]).tolist()
        reference = root_report['segment_summaries'][name]
        errors = [abs(mean-reference['equal_task_delta_logprob_per_token'])]
        errors += [abs(a-b) for a,b in zip(interval,reference['descriptive_task_cluster_bootstrap_CI95'])]
        errors += [abs(float(m)-reference['task_means'][g]) for g,m in zip(ordered,means)]
        max_error = max(max_error, *errors); assert max(errors) < 1e-14
        summaries[name] = dict(mean=mean, descriptive_cluster_CI95=interval, task_groups=16,
            nonempty_segment_rows_per_task={g:len(groups[g]) for g in ordered},
            segment_present_rows=sum(len(v) for v in groups.values()))
    original = inspect_public_ids(); assert original['exact_original_token_reconstruction_count'] == 64
    # Example of float32 cancellation, not a reconstruction of model logits.
    high = np.float32(32.); tiny = np.float32(np.log1p(np.exp(np.float32(-22.))))
    rounded_logprob = float(high - np.float32(high + tiny))
    high_precision_logprob = float(-np.log1p(np.exp(-22.)))
    assert rounded_logprob == 0 and high_precision_logprob < 0
    archived = ROOT / 'artifacts/verified_public_rollout_audit_round29_20261012'
    producer = (archived / 'archived_upstream_open_instruct_rl_utils.py').read_text()
    loader = (archived / 'data_loader.py').read_text()
    assert 'step=step,' in producer and 'step: Training step number.' in producer
    assert 'for step in range(self.training_step, self.num_training_steps):' in loader
    assert 'rollout_model_steps = result.model_steps or [result.model_step for _ in result.responses]' in loader
    out = dict(at=datetime.now(timezone.utc).isoformat(), passed=True, fixed64_matched_original_token_ids=True,
        exact_raw_reconstruction_review=original, exact_shifted_predictor_positions_verified=True,
        selected_tokens_per_model=numeric['RL500']['tokens'], context_min=min(contexts), context_max=max(contexts),
        matched_identity='fragment + fullmemberpath + physicalJSONLrecord_index; no basename or sample-row-order joins',
        summaries=summaries, root_bootstrap_metric_max_difference=max_error,
        weighting='Each row averages its selected token delta, then row means/task, then 16 tasks equally. All_selected includes four rows/task; specific segment means use only rows where the segment is nonempty, with counts reported. This is not pooled-token weighting or a causal population estimate.',
        bootstrap=dict(seed=2026103203, replicates=2000, sampled_units='whole original task,16 draws with replacement', descriptive_only=True),
        termination_selected_score_max_difference=max(term_errors), numeric=numeric,
        zero_logprob_explanation=dict(float32_high_confidence_cancellation_example=rounded_logprob,
            corresponding_float64_example=high_precision_logprob, actual_model_logits_not_saved=True,
            conclusion='Computed zero under an unmasked full-vocab softmax is consistent with float32 cancellation for high-confidence tokens. It does not identify upstream forced tokens or recover the teacher mask.'),
        export_metadata=dict(recorded_step_counts=dict(sorted(steps.items())), fragment_counts=dict(fragments),
            producer_primary_code=str(archived / 'archived_upstream_open_instruct_rl_utils.py'),
            producer_code_lines='112-158 _save_rollouts step passed into RolloutRecord;378-405 save_rollouts_to_disk documents training-step and shards by total_samples_written',
            loader_code_lines='1624 loop step;1773 save(step);1786 separate result.model_steps',
            interpretation='Exported step is a producer training/data-preparation counter; filename shard index is a sample-count shard, neither is action step_count. Separate generation model_steps can differ under asynchronous rollout. Exact behavioral checkpoint for these64 and correspondence to published RL500 remain unproved.',
            original_archived_producer_exact_version_not_reestablished=True),
        inference_scope='Negative archived-action delta is not evidence RL harms reward. The selected fixed task/phase/complete-prefix mixture is not known sampling from the initial or RL500 conditional policies. Even under initial draws the ideal expected log(qRL/qinitial) is -KL(initial||RL), ordinarily negative for any policy change; under RL draws it reverses to +KL(RL||initial). Here neither expectation is identified.',
        unverified_laws=['historical trainer step0 tensor identity', 'behavior checkpoint per archivedsample', 'historical precision and processed temperature/top_p vocabulary/stopping/forcing masks', 'current35B transport and agent continuation success'],
        outcomes_or_label_files_opened=False, model_GPU_API_VM_download_fit_calls=0)
    path = ROOT / 'artifacts/completed_same_context_density_independent_review_round32_20261012.json'
    path.write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps(dict(artifact=str(path), passed=True, selected_tokens=out['selected_tokens_per_model'], max_metric_difference=max_error,
        all_selected=summaries['all_selected'], zero_counts={k:v['exact_zero_tokens'] for k,v in numeric.items()})))


if __name__ == '__main__': main()
