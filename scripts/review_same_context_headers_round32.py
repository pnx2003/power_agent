"""Read-only local headers/public causal IDs; no tensors, labels or model calls."""
import argparse
import collections
from datetime import datetime, timezone
import importlib.util
import json
import math
from pathlib import Path
import struct

ROOT = Path('/cpfs01/pnx/power_agent')
WEIGHTS = ROOT / 'artifacts/RL_published_pair_weights_round32_20261012'
PANEL = ROOT / 'artifacts/rl_same_context_diagnostic_round32_20261012'
SUPPORT = ROOT / 'artifacts/qwen35_isolated_transformers_support_round32_20261012'


def header(path):
    with path.open('rb') as stream:
        size = struct.unpack('<Q', stream.read(8))[0]
        if size > 4 * 1024 * 1024:
            raise ValueError('Not a bounded safetensors header: ' + str(path))
        values = json.loads(stream.read(size))
    return size, {k: v for k, v in values.items() if k != '__metadata__'}


def inspect_weights():
    plan = json.loads((WEIGHTS / 'download_plan.json').read_text())
    inventories, reports = {}, {}
    width = {'BF16': 2, 'F32': 4}
    for model in plan['models']:
        role = model['role']; inventory = {}; files = []
        for entry in model['files']:
            full = WEIGHTS / role / entry['file']
            path = full if full.exists() else full.with_name(full.name + '.partial')
            size, tensors = header(path)
            overlaps = set(inventory) & set(tensors)
            assert not overlaps, overlaps
            inventory.update(tensors)
            intervals = sorted(v['data_offsets'] for v in tensors.values())
            assert intervals[0][0] == 0
            assert all(a[1] == b[0] for a, b in zip(intervals, intervals[1:]))
            assert all(v['data_offsets'][1] - v['data_offsets'][0] == math.prod(v['shape']) * width[v['dtype']] for v in tensors.values())
            required = 8 + size + intervals[-1][1]
            assert required == entry['bytes'], (path, required, entry['bytes'])
            files.append(dict(file=entry['file'], inspected_path=str(path), header_bytes=size,
                              expected_file_bytes=entry['bytes'], observed_file_bytes=path.stat().st_size,
                              complete_final_filename=full.exists(), complete_file_size=path.stat().st_size == required,
                              tensor_count=len(tensors), dtype_counts=dict(collections.Counter(v['dtype'] for v in tensors.values())),
                              header_offsets_shape_bytes_consistent=True))
        inventories[role] = inventory
        language = {k: v for k, v in inventory.items() if k.startswith('model.language_model.') or k == 'lm_head.weight'}
        reports[role] = dict(files=files, tensor_count=len(inventory), language_and_head_tensors=len(language),
                             language_and_head_parameters=sum(math.prod(v['shape']) for v in language.values()),
                             visual_tensors=sum(k.startswith('model.visual.') for k in inventory),
                             mtp_tensors=sum(k.startswith('mtp.') for k in inventory),
                             lm_head=inventory.get('lm_head.weight'),
                             every_file_complete=all(f['complete_final_filename'] and f['complete_file_size'] for f in files))
    index = json.loads((WEIGHTS / 'initial/model.safetensors.index.json').read_text())['weight_map']
    assert set(index) == set(inventories['initial'])
    for f in reports['initial']['files']:
        _, actual = header(Path(f['inspected_path']))
        assert {k for k, v in index.items() if v == f['file']} == set(actual)
    a = {k: v for k, v in inventories['initial'].items() if k.startswith('model.language_model.') or k == 'lm_head.weight'}
    b = inventories['RL500']
    names_equal = set(a) == set(b)
    shapes_equal = names_equal and all(a[k]['shape'] == b[k]['shape'] for k in a)
    drift = [dict(tensor=k, initial=a[k]['dtype'], RL500=b[k]['dtype']) for k in sorted(a.keys() & b.keys()) if a[k]['dtype'] != b[k]['dtype']]
    layers = sorted({int(k.split('.')[3]) for k in a if k.startswith('model.language_model.layers.')})
    assert layers == list(range(32))
    configs = [json.loads((WEIGHTS / r / 'config.json').read_text()) for r in ('initial', 'RL500')]
    source = (SUPPORT / 'wheel5_2_0_modeling_qwen3_5.py').read_text()
    assert '_keys_to_ignore_on_load_unexpected = [r"^mtp.*"]' in source
    return dict(models=reports, initial_index_exact_tensor_file_mapping=True,
                initial_RL_configs_exact_equal=configs[0] == configs[1],
                language_and_head_names_equal=names_equal, language_and_head_shapes_equal=shapes_equal,
                all_32_decoder_layer_names_present=True, language_dtype_differences=drift,
                ignored_initial_MTP_keys=sorted(k for k in inventories['initial'] if k.startswith('mtp.')),
                official_HF_base_ignores_mtp=True,
                no_random_language_initialization_certificate='Actual from_pretrained output_loading_info must show no language/lm_head missing/unexpected/mismatched keys; header parity alone is not actual loading proof.',
                all_weights_ready=all(r['every_file_complete'] for r in reports.values()))


def inspect_public_ids():
    source = PANEL / 'frozen_source/scripts/same_context_token_density_core_round32.py'
    spec = importlib.util.spec_from_file_location('review_round32_core', source)
    core = importlib.util.module_from_spec(spec); spec.loader.exec_module(core)
    rows = [json.loads(line) for line in (PANEL / 'exact_public_token_inputs.jsonl').open()]
    desired = {core.identity(row): row for row in rows}
    assert len(desired) == len(rows) == 64
    matches, lengths, segments = set(), [], collections.Counter()
    for raw_path in {row['raw_source'] for row in rows}:
        sample = next(row for row in rows if row['raw_source'] == raw_path)
        if sample['packet'] == 'old':
            meta_path = ROOT / 'artifacts/tmax_verified_rollout_expansion_round30_20261012' / sample['fragment'] / 'row_metadata.jsonl'
        else:
            meta_path = ROOT / 'artifacts/tmax_preact4_packet_round31_20261012' / sample['fragment'] / 'row_metadata_new.jsonl'
        with Path(raw_path).open() as raw, meta_path.open() as metadata:
            for raw_line, meta_line in zip(raw, metadata, strict=True):
                key = core.identity(json.loads(meta_line))
                if key not in desired: continue
                row = desired[key]
                prompt = core.token_array_from_raw_line(raw_line, 'prompt_tokens')
                response = core.token_array_from_raw_line(raw_line, 'response_tokens')
                span = row['response_spans']; end = span['response_end_exclusive']
                assert row['input_ids'] == prompt + response[:end]
                assert response[end - 1] == 248046
                assert row['fourth_feedback_or_grader_tokens_in_input'] is False
                start = len(prompt) + span['response_start_inclusive']
                assert row['input_ids'][start - 3:start] == [248045, 74455, 198]
                positions = [token['position'] for token in row['selected_fourth_tokens']]
                assert all(start <= p < len(row['input_ids']) for p in positions)
                assert all(row['input_ids'][t['position']] == t['token_id'] for t in row['selected_fourth_tokens'])
                assert list(core.predictor_positions(positions, [1] * len(row['input_ids']))) == [p - 1 for p in positions]
                assert positions[-1] == len(row['input_ids']) - 1
                assert row['mask_uncertainty']['original_author_forced_token_mask_unavailable'] is True
                segments.update(t['segment'] for t in row['selected_fourth_tokens'])
                lengths.append(len(row['input_ids'])); matches.add(key)
    assert matches == set(desired)
    return dict(rows=len(rows), task_groups=len({r['canonical_group'] for r in rows}), exact_original_token_reconstruction_count=len(matches),
                min_full_context_tokens=min(lengths), max_full_context_tokens=max(lengths),
                selected_token_segment_counts=dict(segments), shifted_predictors_verified=True,
                fourth_assistant_role_headers_excluded=True, observed_im_end_scored=True,
                source_raw_outcome_fields_not_decoded=True, label_files_opened=False,
                original_forced_mask_unavailable=True, initial_think_prefill_exclusion_uncertain=True,
                stopping_law_unidentified=True, raw_temperature_one_not_processed_behavior_likelihood=True)


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = dict(at=datetime.now(timezone.utc).isoformat(), public_ids=inspect_public_ids(),
                  headers=inspect_weights(), model_instances_tensor_load_GPU_API_VM_download_calls=0,
                  runner_review=dict(actual_HF5_2_body_path_correct=True, actual_HF5_2_lm_head_path_correct=True,
                                     all_context_hidden_states_preserved=True, only_64_target_logits_per_chunk=True,
                                     logits_float32_logsumexp=True, original_context_without_template_rewrite=True,
                                     missing_language_and_unexpected_guard_present=True,
                                     dtype_scope='Common requested bfloat16 inference; initial exported48 A_log/norm tensors are F32 while RL exports BF16. Not exact original teacher execution precision.',
                                     unused_RL_visual_missing_allowed=True,
                                     source_not_executed=True),
                  scope='Static local public/header review only; download completeness and actual no-missing-text loading must both gate future GPU scoring.')
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(dict(output=str(args.output), public_token_rows=result['public_ids']['rows'], language_shapes_equal=result['headers']['language_and_head_shapes_equal'], all_weights_ready=result['headers']['all_weights_ready'])))


if __name__ == '__main__': main()
