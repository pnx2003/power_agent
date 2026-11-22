"""Frozen, label-free embeddings of actually audited pre-tool training heads.

This prepares inputs for a later supervised selection head; it neither fits a
selector nor samples actors. Training groups, model priors and resource strata
remain separate. Only features.jsonl is opened, never labels or heldout sources.
"""
import argparse
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path('/cpfs01/pnx/power_agent')
OUT = ROOT / 'artifacts/paired_head_embeddings_20261012'
MODEL = Path('/cpfs01/models/Qwen/Qwen3-Embedding-4B')
FEATURES = ROOT / 'artifacts/paired_selection_training_20261012/features.jsonl'


def candidate_text(row, head):
    # Explicit allowlist: no branch observations, final counters or outcomes.
    prefix = row['public_initial_prefix']
    raw = head['raw_response']
    context = json.dumps(dict(root_messages=prefix['root_messages'],
                              root_prompt=prefix['root_prompt']), ensure_ascii=False)
    candidate = json.dumps(dict(reasoning_content=raw.get('reasoning_content'),
                                content=raw.get('content')), ensure_ascii=False)
    return 'Public task and initial context:\n' + context[:12000] + \
        '\nCandidate assistant response before tool execution:\n' + candidate[:16000]


def prepare(output_directory=OUT, input_features=FEATURES):
    import numpy as np
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer

    if os.environ.get('CUDA_VISIBLE_DEVICES') != '1':
        raise RuntimeError('Use physical GPU1; GPU0 runs the existing RRM')
    input_features = Path(input_features)
    rows = [json.loads(line) for line in input_features.read_text().splitlines()]
    if not rows or any(r['split'] != 'training' for r in rows):
        raise ValueError('Expected nonempty audited training-only features')
    output_directory = Path(output_directory)
    output_directory.mkdir(exist_ok=True)
    # Save the actual feature snapshot before local inference. Later exports
    # cannot silently change this run's input rows or text.
    (output_directory / 'input_features.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in rows))
    report = dict(started_at=datetime.now(timezone.utc).isoformat(), pid=os.getpid(),
        phase='loading_frozen_representation', actor_calls=0, model_API_calls=0,
        labels_read=False, heldout_read=False, selector_fitted=False,
        representation_weights_trainable=False, model=str(MODEL), physical_gpu=1,
        input_source=str(input_features), feature_ids=[r['feature_id'] for r in rows],
        independent_task_groups=len({r['public_instruction_group'] for r in rows}),
        chronology='Representation configuration chosen in R22 after the first L8192 c19 labels were known. Later runs may encode new training rows; original heldout actors and labels remain unopened. No retrospective preregistration claim.',
        configuration=dict(local_files_only=True, pooling='Last non-padding token, left padding',
            dtype='bfloat16', attention='sdpa', normalize='L2 full float32 vector',
            context_characters=12000, head_characters=16000, token_cap=8192,
            token_truncation='right', batch_size=2, instruction_prefix=None),
        intended_target='Later separate model-by-resource-stratum amplitude-weighted pair logistic head; not actor RL.',
        limitations=['One nonzero independent training group does not establish learnability or deployment gain.',
            'Representation inference must be included in deployment compute and time when used online.',
            'Dual-tail outcome collection does not certify the one-tail deployment continuation law.'])
    def save():
        report['updated_at'] = datetime.now(timezone.utc).isoformat()
        (output_directory / 'manifest.json').write_text(json.dumps(report, indent=2)+'\n')
    save()
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL), local_files_only=True,
        padding_side='left', truncation_side='right')
    started = time.perf_counter()
    model = AutoModel.from_pretrained(str(MODEL), local_files_only=True,
        torch_dtype=torch.bfloat16, attn_implementation='sdpa').to('cuda:0').eval()
    model.requires_grad_(False)
    report['load_seconds'] = time.perf_counter()-started
    texts = [candidate_text(row, head) for row in rows for head in row['heads']]
    lengths = [len(ids) for ids in tokenizer(texts, padding=False, truncation=False)['input_ids']]
    report.update(phase='embedding_pre_tool_heads', texts=len(texts),
        raw_token_lengths=lengths, truncated_texts=sum(n>8192 for n in lengths),
        completed_texts=0)
    save()
    embedded = []
    started = time.perf_counter()
    for offset in range(0, len(texts), 2):
        batch = tokenizer(texts[offset:offset+2], padding=True, truncation=True,
                          max_length=8192, return_tensors='pt').to('cuda:0')
        with torch.inference_mode():
            output = model(**batch, use_cache=False)
            vectors = F.normalize(output.last_hidden_state[:, -1].float(), p=2, dim=1).cpu().numpy()
        if not bool(torch.all(batch['attention_mask'][:, -1] == 1)) or not np.isfinite(vectors).all():
            raise ValueError('Actual embedding pooling/finite-vector check failed')
        embedded.append(vectors)
        report['completed_texts'] += len(vectors)
        report['embedding_seconds'] = time.perf_counter()-started
        save()
    values = np.concatenate(embedded).reshape(len(rows), 2, -1)
    np.save(output_directory / 'head_embeddings.npy', values)
    report.update(phase='complete_no_selector_fit', shape=list(values.shape),
        embedding_file=str(output_directory / 'head_embeddings.npy'),
        all_unit_norms_verified=bool(np.allclose(np.linalg.norm(values, axis=-1), 1, atol=1e-5)),
        candidate_cosines=[float(np.dot(x[0], x[1])) for x in values],
        cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated())
    save()
    print(json.dumps(dict(manifest=str(output_directory / 'manifest.json'), phase=report['phase'], shape=report['shape'])))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-directory', type=Path, default=OUT)
    parser.add_argument('--input-features', type=Path, default=FEATURES)
    args = parser.parse_args()
    prepare(args.output_directory, args.input_features)
