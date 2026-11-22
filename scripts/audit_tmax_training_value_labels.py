"""Schema-level reward/log-probability availability in downloaded train data."""
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pyarrow.parquet as pq


def main():
    root = Path('/cpfs01/pnx/power_agent/data/terminal_training_trajectories_20261005/allenai__tmax-sft')
    rows = []
    trial_sets = {}
    for path in sorted(root.rglob('*.parquet')):
        file = pq.ParquetFile(path)
        metadata_fields = [field.name for field in file.schema_arrow.field('metadata').type]
        trials = set()
        models = Counter()
        for batch in file.iter_batches(batch_size=256, columns=['metadata']):
            for row in batch.to_pylist():
                meta = row['metadata']
                trials.add(meta['trial_name'])
                models[meta['source_model']] += 1
        success = 'only_success' in str(path)
        trial_sets['success' if success else 'all'] = trials
        rows.append(dict(file=str(path), rows=file.metadata.num_rows,
            top_level_columns=file.schema_arrow.names, metadata_fields=metadata_fields,
            flattened_leaf_names=file.schema.names, source_models=dict(models),
            unique_trial_names=len(trials), author_success_subset=success,
            explicit_reward_field=any(name in ['reward', 'rewards', 'success', 'score', 'verifier_result'] for name in file.schema.names),
            logged_behavior_logprobs=any('logprob' in name.lower() for name in file.schema.names)))
    all_trials, success_trials = trial_sets['all'], trial_sets['success']
    report = dict(at=datetime.now(timezone.utc).isoformat(), source='https://huggingface.co/datasets/allenai/tmax-sft',
        files=rows, success_trial_names_also_in_all=len(all_trials & success_trials),
        all_trial_names_not_in_success=len(all_trials-success_trials),
        success_trial_names_not_in_all=len(success_trials-all_trials),
        labels_exported_online=False, critic_fit=False,
        conclusion='The downloaded schema has author-success membership but no explicit row verifier outcome or logged behavior logprobs. '
                   'Absence from the success subset is retained as unknown, not relabeled as verified failure. '
                   'Teacher source-model trajectories do not directly identify current base-continuation Q0.')
    out = Path('/cpfs01/pnx/power_agent/artifacts/tmax_training_value_label_audit_20261011.json')
    out.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(dict(report=str(out), **{key:value for key,value in report.items() if key.endswith('_all') or key.endswith('_success')})))


if __name__ == '__main__':
    main()
