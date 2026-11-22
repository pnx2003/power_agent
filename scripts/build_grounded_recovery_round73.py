"""Read every action from the independent author-success reference trajectories."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import pyarrow.parquet as pq
from power_agent.training_trajectory_memory import transitions
from power_agent.public_repair_memory_round71 import error_classes, error_entities, action_features
from power_agent.grounded_repair_sampling_round73 import entity_edits, grounded_error_entities


def build():
    records = json.loads((ROOT/'data/terminal_training_trajectories_20261005/reference_index.json').read_text())['records']
    needed = defaultdict(dict)
    for record in records:
        if record['quality'] == 'author_success_subset_not_locally_reverified':
            needed[record['trajectory']['file']][record['trajectory']['row']] = record
    cases = []
    total = resolved_count = 0
    for filename, selected in needed.items():
        offset = 0
        for batch in pq.ParquetFile(ROOT/filename).iter_batches(batch_size=32, columns=['messages']):
            for local, raw in enumerate(batch.to_pylist()):
                record = selected.get(offset+local)
                if record is None:
                    continue
                steps, _ = transitions(raw['messages'])
                for step in steps:
                    total += 1
                    before, action, after = step['feedback_before'], step['action'], step['feedback_after']
                    resolved = error_classes(before)-error_classes(after)
                    if not resolved:
                        continue
                    resolved_count += 1
                    edits = entity_edits(action, grounded_error_entities(before))
                    if not edits:
                        continue
                    cases.append(dict(task_name=record['task_name'], instruction=record['instruction'],
                        error_classes=sorted(resolved), features=sorted(action_features(action)),
                        edit_operations=sorted(edits), before=before, action=action, after=after,
                        trajectory=dict(record['trajectory'], message_index=step['message_index']),
                        source=record['source'], quality=record['quality']))
            offset += batch.num_rows
    result = dict(scope='full_success_grounded_recovery', cases=cases,
        independent_training_tasks=sum(map(len, needed.values())), all_action_transitions=total,
        resolved_error_transitions=resolved_count, retained_entity_edit_transitions=len(cases),
        operations=dict(Counter(o for c in cases for o in c['edit_operations'])),
        errors=dict(Counter(e for c in cases for e in c['error_classes'])),
        labels='Author-success trajectories; observed error disappearance, not causal repair labels.',
        current_task_grades_used=False, extra_model_calls=0)
    output=ROOT/'artifacts/grounded_full_recovery_memory_round73_20261013.json'
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='cases'}))


if __name__=='__main__':
    build()
