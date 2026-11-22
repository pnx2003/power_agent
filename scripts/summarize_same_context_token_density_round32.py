"""Describe paired raw checkpoint scores; no importance weighting or label join."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import numpy as np


def key(row):
    return row['fragment'], row['member'], row['record_index']


def summarize(directory, initial_directory=None):
    manifest = json.loads((directory / 'manifest.json').read_text())
    inputs = [json.loads(line) for line in Path(manifest['public_inputs']).read_text().splitlines()]
    maps = {}
    for role in ('published_start', 'RL500'):
        actual_directory = initial_directory if role == 'published_start' and initial_directory is not None else directory
        path = actual_directory / (role + '_conditional_token_scores.jsonl')
        rows = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
        maps[role] = {key(row): row for row in rows if row['phase'] == 'scored'}
        if len(maps[role]) != sum(row['phase'] == 'scored' for row in rows):
            raise ValueError('Duplicate actual score identity')
    paired = []
    task_segments = defaultdict(lambda: defaultdict(list))
    for public in inputs:
        identity = key(public)
        if not all(identity in maps[role] for role in maps):
            continue
        first, second = (maps[role][identity] for role in ('published_start', 'RL500'))
        signature = lambda row: [(t['position'], t['token_id'], t['segment']) for t in row['token_logprobs']]
        expected = [(t['position'], t['token_id'], t['segment']) for t in public['selected_fourth_tokens']]
        if signature(first) != expected or signature(second) != expected:
            raise ValueError('Actual scoring targets differ from frozen original IDs')
        if first['causal_input_tokens'] != len(public['input_ids']) or second['causal_input_tokens'] != len(public['input_ids']):
            raise ValueError('Actual causal context length differs')
        differences = defaultdict(list)
        for a, b in zip(first['token_logprobs'], second['token_logprobs'], strict=True):
            differences[a['segment']].append(b['logprob'] - a['logprob'])
        differences['all_selected'] = [b['logprob'] - a['logprob'] for a, b in zip(first['token_logprobs'], second['token_logprobs'], strict=True)]
        segments = {}
        for segment, values in differences.items():
            segments[segment] = dict(tokens=len(values), delta_logprob_sum=sum(values), delta_logprob_mean=float(np.mean(values)))
            task_segments[segment][public['canonical_group']].append(float(np.mean(values)))
        endings = []
        for a, b in zip(first['termination_alternative_logprobs'], second['termination_alternative_logprobs'], strict=True):
            if a['position'] != b['position']:
                raise ValueError('Termination diagnostic position differs')
            endings.append(dict(position=a['position'], delta_im_end_vs_endoftext_log_odds=
                (b['im_end_logprob'] - b['endoftext_logprob']) - (a['im_end_logprob'] - a['endoftext_logprob'])))
        paired.append(dict(canonical_group=public['canonical_group'], fragment=public['fragment'],
            member=public['member'], record_index=public['record_index'], segments=segments,
            termination_diagnostic=endings))
    complete = len(paired) == manifest['scorable_rows']
    summaries = {}
    if complete:
        for segment, groups in sorted(task_segments.items()):
            means = np.asarray([np.mean(groups[group]) for group in sorted(groups)])
            # Each original task, rather than each archived row/token, has equal weight.
            rng = np.random.default_rng(2026103203)
            samples = means[rng.integers(0, len(means), size=(2000, len(means)))].mean(axis=1)
            summaries[segment] = dict(task_groups=len(means), equal_task_delta_logprob_per_token=float(means.mean()),
                descriptive_task_cluster_bootstrap_CI95=np.quantile(samples, [.025, .975]).tolist(),
                task_means={group: float(np.mean(values)) for group, values in sorted(groups.items())})
    report = dict(at=datetime.now(timezone.utc).isoformat(), complete=complete,
        fixed_rows=manifest['selected_rows'], paired_rows=len(paired),
        registered_panel=manifest['registration'], bootstrap_seed=2026103203,
        bootstrap_replicates=2000, segment_summaries=summaries, paired_rows_readback=paired,
        score_directories=dict(published_start=str(initial_directory or directory), RL500=str(directory)),
        outcomes_joined=False, neural_fit=False, API_VM_GPU_download_calls=0,
        scope='Descriptive conditional raw full-vocabulary checkpoint change on fixed recorded contexts. '
            'Unknown original forced-token mask and processed stop law prevent trajectory importance weights. '
            'Public starting repository is not byte-proven historical trainer step0; no RL-only causal or current-actor gain claim.')
    path = directory / 'paired_density_descriptive_readback.json'
    path.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(dict(report=str(path), complete=complete, paired_rows=len(paired), segment_summaries=summaries)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--directory', required=True, type=Path)
    parser.add_argument('--initial-directory', type=Path, help='Preserve healthy initial output after an RL-only logging compatibility revision')
    args = parser.parse_args()
    summarize(args.directory, args.initial_directory)
