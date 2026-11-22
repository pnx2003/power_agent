"""Audit completed Sentinel Claw episodes against the author deployment code."""
import collections
import json
import pickle
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from power_agent.sentinel_author_round401 import episode_from_trace
RUN=ROOT/'artifacts/sentinel_audit_round459_20261101'
OLD=ROOT/'artifacts/paper_skills_round458_20261101/baseline/jobs/clawarena_sentinel_author'
CAL=ROOT/'artifacts/paper_baselines_round402_20261027/calibration/clawarena'

def main():
    events=[json.loads(l) for l in (OLD/'paper_baseline_round401.jsonl').open()]
    counts=collections.Counter(x['component'] for x in events)
    scenarios=[];halt_rounds=[]
    for p in sorted((OLD/'runs').glob('*/*/work/sessions/main.jsonl')):
        rows=[json.loads(l) for l in p.open()];q=0;halts=[]
        for x in rows:
            if x.get('is_real_user_question'):q+=1
            if x.get('role')=='assistant' and x.get('content')=='The recovery resource budget is exhausted; ending this attempt.':
                halts.append(q);halt_rounds.append(dict(scenario=p.parents[2].name,round=q))
        scenarios.append(dict(scenario=p.parents[2].name,questions=q,halted_rounds=halts))
    manifest=json.loads((CAL/'healthy_manifest.json').read_text())
    with (CAL/'monitor.pkl').open('rb') as f:fitted=pickle.load(f)
    cal=fitted['calibration'];healthy=[];test_scores=[]
    fitted_tasks=set(fitted['calibration_task_ids'])
    for i,row in enumerate(manifest):
        trace=json.loads(Path(row['trace']).read_text());ep=episode_from_trace(trace,str(i),extended=True,use_sentence_transformers=False)
        cal.monitor.start_episode();peak=max((cal.monitor.score_step(x) for x in ep.X),default=0.)
        unseen=row['task_id'] not in fitted_tasks
        healthy.append(dict(task_id=row['task_id'],steps=len(trace),peak=float(peak),unseen_after_fit=unseen))
        if unseen:test_scores.append(peak)
    out=dict(at=time.time(),old_result_valid_for_algorithm_claim=False,event_counts=dict(counts),scenarios=scenarios,
        budget_halted_rounds=halt_rounds,calibration=dict(healthy=len(manifest),theta=cal.theta,
            fit=len(cal.train_ids),validation=len(cal.val_ids),test=len(cal.test_ids),
            fitted_tasks=len(fitted_tasks),lengths=dict(collections.Counter(x['steps'] for x in healthy)),
            unused_fixture_alarms=sum(x>cal.theta for x in test_scores),unused_fixture_count=len(test_scores),
            original_fold_identity_note='Fitted artifact stores ordinal split IDs, but healthy manifest has grown since fitting; use task IDs absent from the frozen artifact for unambiguous held-out audit.'),
        findings=['Recovery halt persisted across independent Claw questions in a scenario.',
            'Primary author procedure chooses a checkpoint once then runs a bounded continuation; adapter repeatedly rescanned retained alarm prefixes.',
            'Deterministic evidence re-gather incorrectly charged an extra model call.',
            'Branch reset cleared history but retained exhausted recovery counters.',
            'Effectful tool continuation is not an exact reproduction of the author read-only retry runner; old adapter did not enforce its refusal path.',
            'Calibration uses disjoint procedural fixtures, not representative full Claw scenarios; heldout fixture calibration alone does not establish deployment false-alarm rate.'])
    (RUN/'audit.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({k:out[k] for k in ['event_counts','calibration']},indent=2))
    print('halted rounds',len(halt_rounds),'scenarios',len(scenarios))
if __name__=='__main__':main()
