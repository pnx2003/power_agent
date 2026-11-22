"""Read all twenty existing guide traces with quoted contract criticism; labels offline."""
import concurrent.futures
from datetime import datetime, timezone
import json
from pathlib import Path

from tokenizers import Tokenizer
from scripts.audit_agent_rrm_existing_guide import public_input
from scripts.probe_evidence_grounded_criticism import ROOT, evaluate


def main():
    m=json.loads((ROOT/'artifacts/research_expanded_boundary_launch_20261011.json').read_text())
    jobs=[c['matched_guide_job'] for c in m['cells'] if c['arm']=='bounded_thought_guided_hard']
    cells=[next(c for c in m['cells'] if c['job']==job and c['arm']=='guide') for job in jobs]
    assert len(cells)==len(set(jobs))==20
    # The same whole-public-turn truncation as the prior RRM audit, explicitly
    # marked when earlier messages are missing. No hidden reward enters input.
    tokenizer=Tokenizer.from_file('/cpfs01/models/bunny127/Agent-RRM/tokenizer.json')
    def per_host(host):
        selected=[c for c in cells if c['host']==host]
        def call(c):
            task,trajectory,context=public_input(c,tokenizer)
            # The trajectory's first message includes the actor protocol. The
            # critic needs the actual task contract, not instructions to act.
            task=task.split('Task Description:\n',1)[1].split('\n\nCurrent terminal state:',1)[0].strip()
            row=evaluate(host,c['model_name'],dict(case=c['task'],side='unlabeled',task=task,trajectory=trajectory))
            for key in ['expected_verdict','correct']:row.pop(key)
            row.update(job=c['job'],seed=c['seed'],context=context)
            print(json.dumps(dict(host=host,task=c['task'],valid=row['valid'],
                verdict=(row['parsed'] or {}).get('verdict'),usage=row['usage'])),flush=True)
            return row
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            return list(pool.map(call,selected))
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        rows=sum(list(pool.map(per_host,[153,148,157,161])),[])
    # Attach outcomes only after all model requests; disagreements need manual
    # semantic review and are not automatically critic mistakes.
    for row in rows:
        c=next(c for c in cells if c['job']==row['job']);row['offline_verified_reward']=c['result']['reward']
    summary={}
    for model in sorted({r['model'] for r in rows}):
        selected=[r for r in rows if r['model']==model]
        summary[model]=dict(calls=len(selected),valid=sum(r['valid'] for r in selected),
            verdicts={v:sum(r['valid'] and r['parsed']['verdict']==v for r in selected)
                for v in ['defect','satisfied','unknown']},
            returned_output_tokens=sum(r['usage']['completion_tokens'] for r in selected))
    out=dict(at=datetime.now(timezone.utc).isoformat(),rows=rows,summary=summary,
        hidden_reward_used_online=False,concurrency_per_host=4,benchmark_queued=False,
        scope='All twenty fixed existing guide slots, no reward filtering. Quotes establish text grounding only. Unknown is abstention, satisfied is a critic judgment rather than verified proof. Tool proposals are not executed; no counterfactual Q or benchmark gain identified.')
    (ROOT/'artifacts/evidence_grounded_existing_guide_contract_audit_20261011.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
