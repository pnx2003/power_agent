"""CPU readback of saved R34 vectors and matched R32 token scores only."""
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import numpy as np

ROOT = Path('/cpfs01/pnx/power_agent')
OUT = ROOT/'artifacts/rl_full_vocab_next_token_diagnostic_midpoint_v2_round34_20261012'


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def identity(row):
    return tuple(row[k] for k in ('canonical_group', 'fragment', 'member', 'record_index'))


def normalized(vector):
    x = np.asarray(vector, dtype=np.float64)
    z = x-x.max()
    logp = z-np.log(np.exp(z).sum(dtype=np.float64))
    return logp, np.exp(logp)


def main():
    manifest = json.loads((OUT/'manifest.json').read_text())
    metrics = json.loads((OUT/'exact_full_vocab_distribution_metrics.json').read_text())
    partition = json.loads(Path(manifest['tokenizer_ID_partition']).read_text())
    inputs = rows(Path(manifest['public_inputs']))
    new = {role: {identity(row): row for row in rows(OUT/(role+'_full_vocab_targets.jsonl'))}
           for role in ('published_start', 'RL500')}
    metric_rows = {(identity(row), row['segment']): row for row in metrics['rows']}
    top5 = {row['task']: row for row in json.loads((OUT/'reasoning_first_token_top5_descriptive_readback.json').read_text())['rows']}
    old_directories = dict(published_start=ROOT/'artifacts/rl_published_pair_token_diagnostic_dtype_readback_round32_20261012',
        RL500=ROOT/'artifacts/rl_published_pair_token_diagnostic_RL500_serialization_refill1_round32_20261012')
    old_scores, old_inputs = {}, {}
    for role, directory in old_directories.items():
        old_scores[role] = {identity(row): {token['position']: token for token in row.get('token_logprobs', [])}
                           for row in rows(directory/(role+'_conditional_token_scores.jsonl'))}
        old_manifest = json.loads((directory/'manifest.json').read_text())
        old_inputs[role] = {identity(row): row for row in rows(Path(old_manifest['public_inputs']))}
    forward_evidence = []
    for role in new:
        report = json.loads((OUT/(role+'_full_vocab_forward_manifest.json')).read_text())
        assert report['phase'] == 'completed_one_role_full_vocab_registered_targets'
        assert report['completed_rows'] == 16 and report['saved_vectors'] == 46
        assert not (Path('/proc')/str(report['pid'])).exists()
        forward_evidence.append(dict(role=role, pid=report['pid'], process_absent=True,
            contexts=16, saved_vectors=46, actual_language_head_dtypes=report['actual_language_and_head_dtype_counts']))
    checks, crossread = [], []
    metric_errors = defaultdict(list)
    independent = defaultdict(list)
    normalization_errors = []
    top5_errors = []
    for row in inputs:
        key = identity(row)
        for role in new:
            assert row['input_ids'] == old_inputs[role][key]['input_ids']
            assert row['selected_fourth_tokens'] == old_inputs[role][key]['selected_fourth_tokens']
        assert not row['fourth_feedback_or_grader_tokens_in_input']
        for registered in row['registered_targets']:
            segment = registered['segment']
            recorded = metric_rows[key, segment]
            if not registered['available']:
                assert recorded['phase'] == 'unavailable_segment_no_substitution'
                checks.append(dict(task=row['task'], segment=segment, available=False))
                continue
            logps, probabilities = {}, {}
            target = registered['target_position']
            observed_id = registered['observed_token_id']
            for role in new:
                saved = next(t for t in new[role][key]['targets'] if t['segment'] == segment)
                assert saved['target_position'] == target and saved['predictor_position'] == target-1
                assert saved['observed_token_id'] == observed_id == row['input_ids'][target]
                vector = np.load(saved['raw_logits'], allow_pickle=False)
                assert vector.dtype == np.float32 and vector.shape == (248320,) and np.isfinite(vector).all()
                logps[role], probabilities[role] = normalized(vector)
                normalization_errors.append(abs(probabilities[role].sum()-1))
                old = old_scores[role][key][target]
                assert old['token_id'] == observed_id
                delta = float(logps[role][observed_id])-old['logprob']
                crossread.append(dict(task=row['task'], source_identity=list(key), role=role, segment=segment,
                    target_position=target, predictor_position=target-1, observed_id=observed_id,
                    R32_logprob=old['logprob'], R34_logprob=float(logps[role][observed_id]),
                    signed_delta=delta, absolute_delta=abs(delta)))
                if segment == 'reasoning':
                    expected = top5[row['task']][role]
                    indices = np.argsort(vector)[-5:][::-1].tolist()
                    assert [r['id'] for r in expected] == indices
                    top5_errors.extend(abs(r['prob']-float(probabilities[role][r['id']])) for r in expected)
            lp, lq = logps['published_start'], logps['RL500']
            p, q = probabilities['published_start'], probabilities['RL500']
            logmixture = np.logaddexp(lp, lq)-np.log(2.)
            values = dict(KL_initial_to_RL=float(np.sum(p*(lp-lq), dtype=np.float64)),
                KL_RL_to_initial=float(np.sum(q*(lq-lp), dtype=np.float64)),
                Jensen_Shannon=float((np.sum(p*(lp-logmixture))+np.sum(q*(lq-logmixture)))/2),
                total_variation=float(np.sum(np.abs(p-q))/2),
                entropy_initial=float(-np.sum(p*lp)), entropy_RL=float(-np.sum(q*lq)),
                observed_token_probability_initial=float(p[observed_id]), observed_token_probability_RL=float(q[observed_id]),
                observed_token_logprob_initial=float(lp[observed_id]), observed_token_logprob_RL=float(lq[observed_id]),
                nonoperative_mass_initial=float(p[partition['nonoperative_ids']].sum()),
                nonoperative_mass_RL=float(q[partition['nonoperative_ids']].sum()))
            assert values['KL_initial_to_RL'] >= -1e-12 and values['KL_RL_to_initial'] >= -1e-12
            assert -1e-12 <= values['Jensen_Shannon'] <= np.log(2)+1e-12
            assert 0 <= values['total_variation'] <= 1+1e-12
            for name, value in values.items():
                metric_errors[name].append(abs(value-recorded['metrics'][name]))
            special = {}
            for name, index in [('im_end', 248046), ('endoftext', 248044)]:
                special[name] = dict(initial=float(p[index]), RL=float(q[index]))
                for role in special[name]:
                    metric_errors['special_'+name+'_'+role].append(abs(special[name][role]-recorded['metrics']['special_token_probabilities'][name][role]))
            independent[segment].append(dict(values=values, special=special))
            checks.append(dict(task=row['task'], segment=segment, available=True,
                target_position=target, predictor_position=target-1, full_vocab=248320))
    mean_errors, means = {}, {}
    for segment, values in independent.items():
        stored = metrics['segment_equal_task_means'][segment]
        assert len(values) == stored['original_task_count']
        means[segment] = {name: float(np.mean([r['values'][name] for r in values])) for name in stored['equal_original_task_mean']}
        for name, value in means[segment].items():
            mean_errors[segment+'.'+name] = abs(value-stored['equal_original_task_mean'][name])
        for name in ('im_end', 'endoftext'):
            for role in ('initial', 'RL'):
                value = float(np.mean([r['special'][name][role] for r in values]))
                mean_errors[segment+'.'+name+'.'+role] = abs(value-stored['equal_original_task_special_probabilities'][name][role])
    assert len(checks) == 48 and len(crossread) == 92
    maximum_metric_error = max(max(v) for v in metric_errors.values())
    assert maximum_metric_error < 1e-12 and max(mean_errors.values()) < 1e-12
    deltas = {}
    for role in new:
        selected = [r for r in crossread if r['role'] == role]
        deltas[role] = dict(matched_targets=len(selected), maximum_absolute_delta=max(r['absolute_delta'] for r in selected),
            mean_absolute_delta=float(np.mean([r['absolute_delta'] for r in selected])),
            maximum_delta_row=max(selected, key=lambda r: r['absolute_delta']))
    report = dict(reviewed_at=datetime.now(timezone.utc).isoformat(), passed=True,
        full_vector_count=92, registered_targets=46, unavailable_segments=2, actual_forward_evidence=forward_evidence,
        independent_normalization=dict(dtype='float64', max_probability_sum_error=max(normalization_errors)),
        independent_metric_readback=dict(max_absolute_metric_error=maximum_metric_error,
            max_errors_by_metric={k:max(v) for k,v in metric_errors.items()},
            max_absolute_equal_task_mean_error=max(mean_errors.values()), equal_task_means=means,
            KL_JS_TV_bounds_passed=True, complete_vocabulary_size=248320, nonoperative_ids_used=243),
        R32_matched_observed_target_logprob_crossread=deltas,
        all_source_input_ID_lists_and_observed_positions_match=True,
        R32_comparison_scope='Same source identity, complete original input ID list and target t. R34 uses at-most3 head rows plus CPU FP64 normalization; R32 used head chunks64 plus FP32 log-normalization. Numerical differences are readback, not proof of exact byte-identical logits or new model execution.',
        top5_readback=dict(actual_first_reasoning_top5_IDs_match_saved_vectors=True,max_probability_error=max(top5_errors),
            decoded_text_source=str(OUT/'reasoning_first_token_top5_descriptive_readback.json'),
            interpretation='First-word changes such as TH/Good/Now/I can reflect opening phrasing. Large TV at these14 positions does not establish a semantic strategy change or that RL globally concentrates on reasoning.'),
        scope='All available registered positions retained with task-equal means. One-step conditional distributions on observed histories, not whole-trajectory divergence, pure RL causal isolation, current35B value or eventual Agent gain.',
        crossread_rows=crossread, position_checks=checks,
        reviewer_calls=dict(GPU=0,model=0,API=0,VM=0,download=0,fit=0,actor=0,rerun=0))
    target = OUT/'independent_actual_full_vector_and_R32_crossread_review.json'
    target.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps(dict(artifact=str(target), max_metric_error=maximum_metric_error,
        max_mean_error=max(mean_errors.values()), normalization_error=max(normalization_errors),
        crossread={role:{k:v for k,v in result.items() if k!='maximum_delta_row'} for role,result in deltas.items()},
        means={k: {name:v[name] for name in ['total_variation','entropy_initial','entropy_RL']} for k,v in means.items()})))


if __name__ == '__main__':
    main()
