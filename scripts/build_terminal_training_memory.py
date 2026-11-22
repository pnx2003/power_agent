"""Profile published rollouts and build independently sourced experience cards."""

from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path

import pyarrow.parquet as pq

from power_agent.reference_context import normalized
from power_agent.training_trajectory_memory import (
    experience_segments, task_instruction, transitions, words,
)
from scripts.download_terminal_training_trajectories import ROOT


TASK_ROOT = Path('/cpfs01/pnx/terminal-bench-2-1/tasks')


def iter_rows(path):
    index = 0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=32):
        for row in batch.to_pylist():
            yield index, row
            index += 1


def build():
    benchmark = [normalized(p.read_text()) for p in TASK_ROOT.glob('*/instruction.md')]
    profiles, primary, supplemental = [], {}, {}
    success_ids, task_pairs = set(), {}
    ordered = sorted(ROOT.rglob('*.parquet'),
                     key=lambda p: (not ('only_success' in str(p)), str(p)))
    for path in ordered:
        relative = path.relative_to(ROOT)
        repo = relative.parts[0].replace('__', '/', 1)
        source_path = '/'.join(relative.parts[1:])
        is_tmax = repo == 'allenai/tmax-sft'
        author_success = is_tmax and 'only_success' in source_path
        source = 'https://huggingface.co/datasets/'+repo
        quality = ('author_success_subset_not_locally_reverified' if author_success else
                   'published_sft_rollout_no_row_level_verifier_reward')
        stats = Counter()
        unique_tasks = set()
        for index, row in iter_rows(path):
            messages = row.get('messages') or row.get('conversations')
            instruction = task_instruction(row, messages)
            meta = row.get('metadata') or row
            task_id = meta.get('task') or f'{source_path}:row-{index}'
            trial = meta.get('trial_name') or f'{task_id}:row-{index}'
            if author_success:
                success_ids.add(trial)
            steps, complete = transitions(messages)
            stats['rows'] += 1
            stats['assistant_messages'] += sum(m['role'] == 'assistant' for m in messages)
            stats['action_feedback_pairs'] += len(steps)
            stats['rows_with_action_feedback'] += bool(steps)
            stats['rows_with_completion_marker'] += complete
            recoveries = sum(s['kind'] == 'recovery' for s in steps)
            stats['rows_with_recovery_pairs'] += bool(recoveries)
            stats['recovery_pairs'] += recoveries
            # Exact instruction check only: this is not semantic decontamination.
            clean = normalized(instruction)
            overlaps = any(b == clean or (len(b) > 80 and b in clean) for b in benchmark)
            stats['exact_benchmark_instruction_overlap'] += overlaps
            unique_tasks.add(task_id)
            if is_tmax and not author_success:
                if trial in success_ids:
                    outcome = 'present_in_author_success_subset'
                else:
                    outcome = 'absent_from_author_success_subset_outcome_not_explicit'
                pair = task_pairs.setdefault(task_id, {'success': [], 'other': []})
                category = 'success' if trial in success_ids else 'other'
                pair[category].append(dict(trial_name=trial, row=index, outcome=outcome,
                                            completion_marker=complete))
                continue
            if not steps or overlaps or (not author_success and not complete):
                continue
            segments = experience_segments(steps)
            record = dict(task_name=f'{repo}:{task_id}', instruction=instruction,
                          source=source, source_file=source_path,
                          quality=quality, completion_marker=complete,
                          trajectory=dict(file=str(path), row=index),
                          segments=segments,
                          search_terms=' '.join(sorted(words(' '.join(
                              s['decision']+' '+s['action'] for s in steps)))),
                          decision_excerpts='\n\n'.join(s['text'] for s in segments))
            library = primary if author_success else supplemental
            key = (repo, clean)
            # Keep diverse tasks, choosing a compact trace with useful feedback.
            score = min(2, recoveries)*2+min(2, sum(s['kind']=='verification_action' for s in steps))-.01*len(steps)
            if key in library and score <= library[key][0]:
                continue
            if not author_success and key not in library and sum(k[0]==repo for k in library) >= 2000:
                continue
            library[key] = (score, record)
        stats['unique_task_ids'] = len(unique_tasks)
        stats['author_success_subset'] = author_success
        profiles.append(dict(repo=repo, source_file=source_path, counts=dict(stats)))
        print(json.dumps(profiles[-1]), flush=True)

    def save(name, library, description):
        records = [r for _, r in library.values()]
        result = dict(scope='terminal_training_trajectories', description=description,
                      records=records)
        ROOT.joinpath(name).write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
        return len(records)

    primary_count = save('reference_index.json', primary,
                         'Tmax author success subset, one trace per independent instruction')
    supplementary_count = save('supplemental_reference_index.json', supplemental,
                               'Other SFT sources with a completion marker; row-level reward unknown')
    paired = {task: pair for task, pair in task_pairs.items() if pair['success'] and pair['other']}
    ROOT.joinpath('tmax_attempt_groups.json').write_text(json.dumps(dict(
        source='https://huggingface.co/datasets/allenai/tmax-sft',
        outcome_interpretation='Nonmembership alone is not an explicit failure label',
        tasks=paired), indent=2)+'\n')
    report = dict(at=datetime.now(timezone.utc).isoformat(), profiles=profiles,
                  primary_memory_tasks=primary_count, supplemental_memory_tasks=supplementary_count,
                  tmax_tasks_with_success_and_other_attempts=len(paired),
                  evaluation_check='Exact normalized instruction match only; not semantic proof',
                  online_default='Tmax success-only reference_index.json',
                  trajectories_executed_locally=False, parameters_updated=False)
    ROOT.joinpath('memory_manifest.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='profiles'}), flush=True)


if __name__ == '__main__':
    build()
