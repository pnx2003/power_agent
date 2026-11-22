"""Verify real result usage against primary/proposal/critic ledgers."""
import json
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
from scripts.run_research_expanded_boundary import ROOT,MANIFEST


def main():
    m=json.loads(MANIFEST.read_text());rows=[]
    for c in m['cells']:
        if c['arm'] not in ['reasoned_original_hard','reasoned_guided_hard','bounded_thought_guided_hard']:continue
        paths=sorted(Path(c['job']).glob('*/agent/cumulative_mcmc_events.jsonl'))
        if not paths:continue
        events=[json.loads(line) for line in paths[-1].read_text().splitlines()]
        counts=Counter(r['event'] for r in events)
        summaries=[r for r in events if r['event']=='action_boundary_summary']
        summary=summaries[-1] if summaries else None
        row=dict(arm=c['arm'],host=c['host'],task=c['task'],seed=c['seed'],job=c['job'],event_counts=dict(counts),
            reasoned_verdicts=sum(r['event']=='reasoned_critic_returned' for r in events),
            bounded_thought_echo_verdicts=sum(r['event']=='bounded_thought_critic_scored' for r in events),
            invalid_returned_verdicts=sum(r['event']=='reasoned_critic_returned' and not r['verdict_valid'] for r in events),
            unreturned_usage_unknown_events=sum(bool(r.get('unreturned_usage_unknown')) for r in events),
            has_final_ledger=summary is not None,has_result=c.get('result') is not None)
        if summary:
            ledger=summary['generation_ledger'];total=sum(ledger[k] for k in ['incumbent_generated_tokens','proposal_generated_tokens','critic_generated_tokens'])
            row.update(generation_ledger=ledger,total_ledger_output=total,returned_output=summary['returned_output_tokens'])
            assert total==summary['returned_output_tokens']
            if c.get('result'):
                row['result_output']=c['result']['n_output_tokens']
                assert total==row['result_output']
        rows.append(row)
    out=dict(at=datetime.now(timezone.utc).isoformat(),passed=True,rows=rows,
        completed_result_and_ledger_checks=sum(r['has_final_ledger'] and r['has_result'] for r in rows),
        invalid_returned_verdicts=sum(r['invalid_returned_verdicts'] for r in rows),
        unreturned_usage_unknown_events=sum(r['unreturned_usage_unknown_events'] for r in rows),
        scope='Every returned primary/proposal/critic token agrees with completed real-result output. Ongoing and server-side unreturned timeout usage are not represented as complete total compute; input/cache/tool costs remain separately reported.')
    path=ROOT/'artifacts/reasoned_transport_usage_audit_20261011.json'
    path.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({k:v for k,v in out.items() if k!='rows'}))


if __name__=='__main__':main()
