"""Attach observed rerun evidence to the independent success-training examples."""
from collections import Counter,defaultdict
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import pyarrow.parquet as pq
from power_agent.training_trajectory_memory import transitions
from power_agent.public_repair_memory_round71 import action_features


def main():
    index=json.loads((ROOT/'data/terminal_training_trajectories_20261005/reference_index.json').read_text())
    instructions={r['task_name']:r['instruction']for r in index['records']}
    records=json.loads((ROOT/'artifacts/public_progress_training_data_round76_20261013.json').read_text())['records']
    needed=defaultdict(lambda:defaultdict(list))
    for r in records:
        if r['rerun_verified']==1 and ' '.join(r['full_action'].split())!=r['failed_command']:
            needed[r['trajectory']['file']][r['trajectory']['row']].append(r)
    cases=[]
    for filename,rows in needed.items():
        offset=0
        for batch in pq.ParquetFile(ROOT/filename).iter_batches(batch_size=32,columns=['messages']):
            for i,raw in enumerate(batch.to_pylist()):
                selected=rows.get(offset+i)
                if not selected:continue
                steps,_=transitions(raw['messages']);by={s['message_index']:s for s in steps}
                for r in selected:
                    step=by[r['trajectory']['message_index']];verify=by[r['verification_message_index']]
                    cases.append(dict(task_name=r['task'],instruction=instructions[r['task']],
                        error_classes=r['before_errors'],features=sorted(action_features(step['action'])),
                        before=step['feedback_before'],action=step['action'],after=step['feedback_after'],
                        verified_action=verify['action'],verified_feedback=verify['feedback_after'],
                        trajectory=r['trajectory'],verification_message_index=r['verification_message_index'],
                        source=r['source'],quality='author_success_with_public_rerun_evidence_not_causal_label'))
            offset+=batch.num_rows
    result=dict(scope='verified_public_recovery_memory',cases=cases,transitions=len(cases),
        independent_tasks=len(set(c['task_name']for c in cases)),
        error_classes=dict(Counter(e for c in cases for e in c['error_classes'])),
        current_task_grades_used=False,rerun_evidence_not_causal_counterfactual=True)
    (ROOT/'artifacts/verified_public_recovery_memory_round77_20261013.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items()if k!='cases'}))


if __name__=='__main__':main()
