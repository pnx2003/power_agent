"""Actual final files, causal-ID token semantics and transport receipt checks."""
from datetime import datetime, timezone
import json
from pathlib import Path

from scripts.review_same_context_headers_round32 import inspect_weights

ROOT = Path('/cpfs01/pnx/power_agent')
W = ROOT / 'artifacts/RL_published_pair_weights_round32_20261012'
T = ROOT / 'artifacts/RL500_same_context_metadata_preparation_round32_20261012'
S = ROOT / 'artifacts/qwen35_isolated_transformers_support_round32_20261012'


def coverage():
    old = json.loads((W / 'parallel_range_continuation/receipt.json').read_text())
    new = json.loads((W / 'uncovered_suffix_continuation/receipt.json').read_text())
    assert new['phase'] == 'terminal_all_published_files_complete'
    assert new['actual_gap_bytes'] == new['expected_gap_bytes'] == 1031919698
    assert len(new['ranges']) == 6 and all(r['phase'] == 'complete' for r in new['ranges'])
    assert not old['six_proxy_names_present'] and not new['six_proxy_names_present']
    records = []
    for file in old['files']:
        key = (file['role'], file['file']); total = file['expected_bytes']
        spans = [(0, file['prefix_bytes'])]
        for receipt in (old, new):
            for row in receipt['ranges']:
                if (row['role'], row['file']) != key: continue
                actual = row.get('actual_bytes', 0)
                assert 0 <= actual <= row['end'] - row['start'] + 1
                if not actual: continue
                assert row['http_status'] == 206
                assert row['content_range'] == f"bytes {row['start']}-{row['end']}/{total}"
                expected_url = ('https://huggingface.co/hamishivi/Qwen3.5-9B/resolve/main/' if key[0] == 'initial'
                    else 'https://huggingface.co/allenai/tmax-9b/resolve/step_500/') + key[1]
                assert row['source_url'] == expected_url
                spans.append((row['start'], row['start'] + actual))
        spans.sort(); cursor = 0
        for start, end in spans:
            assert start == cursor, (key, start, cursor)
            cursor = end
        assert cursor == total
        final = W / key[0] / key[1]
        assert final.is_file() and final.stat().st_size == total
        records.append(dict(role=key[0], file=key[1], total_bytes=total, prefix_bytes=file['prefix_bytes'],
            successful_or_partial_original_ranges=sum((r['role'], r['file']) == key and r.get('actual_bytes', 0) > 0 for r in old['ranges']),
            additional_exact_suffix_ranges=sum((r['role'], r['file']) == key for r in new['ranges']),
            contiguous_unique_byte_coverage=True))
    assert sum(r['total_bytes'] for r in records) == 37213973888
    return dict(phase=new['phase'], terminal_at=new['finished_at'], files=records, total_bytes=37213973888,
                completed_suffix_ranges=6, gap_bytes=1031919698, original_receipt=str(W / 'parallel_range_continuation/receipt.json'),
                final_receipt=str(W / 'uncovered_suffix_continuation/receipt.json'), six_proxies_absent=True)


def tokenizer():
    initial_vocab = json.loads((T / 'initial_vocab.json').read_text())
    rl = json.loads((T / 'rl500_tokenizer.json').read_text())
    assert initial_vocab == rl['model']['vocab'] and len(initial_vocab) == 248044
    initial_merges = [line.rstrip('\n').split(' ') for line in (T / 'initial_merges.txt').open()]
    assert initial_merges == rl['model']['merges'] and len(initial_merges) == 247587
    a = json.loads((T / 'initial_tokenizer_config.json').read_text())
    b = json.loads((T / 'rl500_tokenizer_config.json').read_text()); assert a == b
    added = {int(row['id']): {k: v for k, v in row.items() if k != 'id'} for row in rl['added_tokens']}
    assert added == {int(k): v for k, v in a['added_tokens_decoder'].items()}
    assert len(added) == 33
    specials = {v['content']: k for k, v in added.items()}
    assert specials['<|endoftext|>'] == 248044 and specials['<|im_start|>'] == 248045 and specials['<|im_end|>'] == 248046
    assert (T / 'initial_chat_template.jinja').read_bytes() == (T / 'rl500_chat_template.jinja').read_bytes()
    return dict(base_vocab_count=len(initial_vocab), ordered_merge_count=len(initial_merges), operative_added_count=len(added),
        operative_vocabulary_size=248077, model_vocabulary_size=248320,
        complete_vocab_IDs_equal=True, complete_ordered_merges_equal=True, added_ID_properties_equal=True,
        special_token_IDs_equal=True, shared_special_tokens=specials, external_template_bytes_equal=True,
        original_initial_fast_frontend_fully_verified=False, retemplating_or_reencoding_permitted=False,
        scope='Complete vocabulary, ordered merges and special-token semantics suffice for identical recorded-ID scoring. Initial full tokenizer JSON/frontend is not reconstructed or asserted identical.')


def main():
    output = W / 'model_tokenizer_readiness.json'
    if output.exists(): raise RuntimeError('Keep completed readiness report immutable')
    headers = inspect_weights(); assert headers['all_weights_ready']
    assert headers['language_and_head_names_equal'] and headers['language_and_head_shapes_equal']
    transport = coverage(); tokens = tokenizer()
    train_meta = ROOT / 'artifacts/tmax_verified_rollout_expansion_round30_20261012/swerl_qwen35_9b_fp32lm_dppo_g32__42__1779685677/inherited_source_metadata.json'
    meta = json.loads(train_meta.read_text())
    def models(value):
        if isinstance(value, dict):
            for key, item in value.items():
                if key == 'model_name': yield item
                else: yield from models(item)
        elif isinstance(value, list):
            for item in value: yield from models(item)
    assert 'hamishivi/Qwen3.5-9B' in list(models(meta))
    metadata_receipt = json.loads((T / 'download_receipt.json').read_text())
    # Actual saved metadata configs must equal the config files to be loaded.
    assert json.loads((W / 'initial/config.json').read_text()) == json.loads((T / 'initial_config.json').read_text())
    assert json.loads((W / 'RL500/config.json').read_text()) == json.loads((T / 'rl500_config.json').read_text())
    assert json.loads((W / 'initial/model.safetensors.index.json').read_text()) == json.loads((T / 'initial_model_index.json').read_text())
    support = json.loads((S / 'actual_isolated_CPU_support_readiness.json').read_text())
    assert support['transformers_version'] == '5.2.0' and support['torch_version'] == '2.9.1+cu129'
    assert support['config_class'] == 'Qwen3_5Config' and support['logits_to_keep_present']
    source = S / 'wheel5_2_0_modeling_qwen3_5.py'
    assert '_keys_to_ignore_on_load_unexpected = [r"^mtp.*"]' in source.read_text()
    old = ROOT / 'artifacts/rl_published_pair_token_diagnostic_round32_20261012'
    revision = ROOT / 'artifacts/rl_published_pair_token_diagnostic_dtype_readback_round32_20261012'
    assert (old / 'exact_public_token_inputs.jsonl').read_bytes() == (revision / 'exact_public_token_inputs.jsonl').read_bytes()
    assert (old / 'panel_registration.json').read_bytes() == (revision / 'panel_registration.json').read_bytes()
    report = dict(at=datetime.now(timezone.utc).isoformat(), passed=True,
        published_documented_starting_artifact_verified=True, RL500_provenance_verified=True,
        tokenizer_ID_and_merge_parity_verified=True, shared_special_token_ids_verified=True, model_API_support_verified=True,
        all_five_final_files_exact_size=True, contiguous_original_and_recovered_byte_coverage_verified=True,
        language_and_head_tensor_names_shapes_complete=True,
        historical_step0_byte_identity_verified=False, causal_RL_only_effect_identified=False,
        transport=transport, final_safetensor_header_audit=headers, tokenizer_semantics=tokens,
        provenance=dict(documented_start_repo='hamishivi/Qwen3.5-9B', documented_start_revision='main',
            documented_training_metadata=str(train_meta), RL_repo='allenai/tmax-9b', RL_revision='step_500',
            saved_primary_metadata_receipt=str(T / 'download_receipt.json'),
            scope='Actual downloaded documented public starting repository versus public RL500. This is not byte-proven historical trainer step0 or a causal RL-only comparison.'),
        model_API=dict(actual_CPU_support=str(S / 'actual_isolated_CPU_support_readiness.json'),
            loader='Qwen3_5ForConditionalGeneration', body='model.model.language_model', head='model.lm_head',
            actual_checkpoint_load_missing_unexpected_mismatched_or_error_guard_required=True,
            actual_no_random_language_initialization_verified=False, allowed_unused_missing='model.visual.* only'),
        precision=dict(requested_dtype='bfloat16', initial_exported_F32_language_tensors=48,
            actual_loaded_parameter_dtype_readback_pending=True, generic_keep_flags='Ordinary keep-FP32 acts on FP16 only; strict flag acts on FP16/BF16 and submodule flags are gathered. Actual flags/dtypes will be recorded.',
            historical_execution_precision_reproduced=False),
        interpretation_limits=['Full 248320-vocab unmasked temperature1 diagnostic; historical processed sampling probabilities, forcing masks and stopping law not recovered.',
            'No value/gain/current35B transport or trajectory importance-weight claim.', 'No labels/reward files opened by this readiness helper.'],
        own_model_tensor_payload_load_GPU_API_VM_download_calls=0,
        scalar_forward_revision=str(revision / 'manifest.json'))
    output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(dict(path=str(output), passed=True, expected_bytes=transport['total_bytes'], complete_language_tensors=427)))


if __name__ == '__main__': main()
