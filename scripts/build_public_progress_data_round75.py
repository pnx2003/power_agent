"""Audit public next-feedback labels against later reruns in training traces."""
from collections import Counter,defaultdict
import argparse
import json
from pathlib import Path
import re
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import pyarrow.parquet as pq
from tokenizers import Tokenizer
from power_agent.training_trajectory_memory import transitions,excerpt,task_instruction
from power_agent.public_repair_memory_round71 import error_classes
from power_agent.reference_context import normalized


def command_key(action):return ' '.join(action.split())


def main(all_success_attempts=False):
    index=json.loads((ROOT/'data/terminal_training_trajectories_20261005/reference_index.json').read_text())
    needed=defaultdict(dict)
    allowed={}
    for r in index['records']:
        if r['quality']=='author_success_subset_not_locally_reverified':
            needed[r['trajectory']['file']][r['trajectory']['row']]=r
            allowed[normalized(r['instruction'])]=r
    tokenizer=Tokenizer.from_file('/cpfs01/pnx/models/Qwen/Qwen3.6-35B-A3B/tokenizer.json')
    records=[]
    for filename,selected in needed.items():
        offset=0
        for batch in pq.ParquetFile(ROOT/filename).iter_batches(batch_size=32,columns=['messages']):
            for i,raw in enumerate(batch.to_pylist()):
                row=offset+i
                r=(allowed.get(normalized(task_instruction(raw,raw['messages'])))
                   if all_success_attempts else selected.get(row))
                if r is None:continue
                steps,_=transitions(raw['messages'])
                for j,s in enumerate(steps):
                    before=error_classes(s['feedback_before'])
                    if not before:continue
                    after=error_classes(s['feedback_after'])
                    absent=not before.intersection(after)
                    future=steps[j+1:j+4]
                    no_recur=absent and not any(before.intersection(error_classes(t['feedback_after']))for t in future)
                    verification=None;verification_step=None
                    failed_command=command_key(steps[j-1]['action'])if j else None
                    if failed_command:
                        for t in [s]+future:
                            if command_key(t['action'])!=failed_command:continue
                            returned=error_classes(t['feedback_after'])
                            if before.intersection(returned):verification=0
                            elif '(exit_code=0)'in t['feedback_after']:verification=1
                            else:continue
                            verification_step=t['message_index'];break
                    escaped=json.dumps(s['action'],ensure_ascii=False)[1:-1]
                    prefix_ids=tokenizer.encode(escaped,add_special_tokens=False).ids[:128]
                    records.append(dict(task=r['task_name'],source=r['source'],trajectory=dict(file=filename,row=row,message_index=s['message_index']),
                        before=excerpt(s['feedback_before'],1200),action_prefix=tokenizer.decode(prefix_ids,skip_special_tokens=False),
                        prefix_token_count=len(prefix_ids),before_errors=sorted(before),after_errors=sorted(after),
                        next_feedback_absent=int(absent),no_recur_three_steps=int(no_recur),
                        rerun_verified=verification,verification_message_index=verification_step,
                        failed_command=failed_command,full_action=s['action'],after=excerpt(s['feedback_after'],800)))
            offset+=batch.num_rows
    summary=dict(training_tasks=sum(len(v)for v in needed.values()),error_state_actions=len(records),
        success_attempts='All author-success attempts of the same independent reference instructions'if all_success_attempts else'One selected attempt per reference instruction',
        next_feedback_labels=dict(Counter(r['next_feedback_absent']for r in records)),
        no_recur_labels=dict(Counter(r['no_recur_three_steps']for r in records)),
        rerun_labels=dict(Counter(str(r['rerun_verified'])for r in records)),
        errors=dict(Counter(e for r in records for e in r['before_errors'])),
        verified_errors=dict(Counter(e for r in records if r['rerun_verified']is not None for e in r['before_errors'])),
        scope='Independent success-training public transitions only; observable feedback labels, not causal action values.',
        current_task_grades_used=False,online_teacher_calls=0,all_original_error_classes_must_disappear=True)
    tag='round76'if all_success_attempts else'round75'
    output=ROOT/'artifacts'/f'public_progress_training_data_{tag}_20261013.json'
    output.write_text(json.dumps(dict(summary=summary,records=records),ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(summary))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--all-success-attempts',action='store_true');args=parser.parse_args();main(args.all_success_attempts)
