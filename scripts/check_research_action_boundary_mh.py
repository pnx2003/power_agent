"""Paired verifier and realized-cost summary for the boundary development pilot."""
import json
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path

from scripts.run_research_action_boundary_mh import MANIFEST,collect,host_ready
from scripts.run_tb21_v79_sampling import ROOT,alive


def events(job):
    paths=sorted(Path(job).glob('*/agent/cumulative_mcmc_events.jsonl'))
    counts=Counter();totals=Counter();summary={}
    if not paths:return dict(counts={},totals={},summary={})
    for line in paths[-1].open():
        name=line.split('"',4)[3];counts[name]+=1
        if name=='action_boundary_proposal':
            row=json.loads(line);totals['scored_proposals']+=1
            totals['accepted_proposals']+=row['accepted']
            totals['proposal_wall_sec']+=row['proposal_wall_seconds']
        elif name=='public_value_scored':
            row=json.loads(line);totals['critic_prompt_tokens']+=row['prompt_tokens']
            totals['critic_output_tokens']+=row['completion_tokens']
        elif name=='action_boundary_summary':summary=json.loads(line)
    return dict(counts=dict(counts),totals=dict(totals),summary=summary)


def main():
    manifest=collect(json.loads(MANIFEST.read_text()));rows=[]
    for cell in manifest['cells']:
        row={k:cell[k] for k in ('host','task','arm','seed','status','agent_timeout_sec','job')}
        row.update(process_alive=alive(cell.get('pid')),sampling=events(cell['job']))
        if cell.get('result'):row['result']=cell['result']
        rows.append(row)
    summary={}
    for arm in manifest['arms']:
        chosen=[r for r in rows if r['arm']==arm]
        done=[r for r in chosen if 'result' in r]
        scored=[r for r in done if r['result']['exception'] is None and r['result']['reward'] is not None]
        summary[arm]=dict(total=len(chosen),completed=len(done),scored=len(scored),
            passed=sum(r['result']['reward']==1 for r in scored),
            errors=sum(r['result']['exception'] is not None for r in done),
            running=sum(r['process_alive'] for r in chosen))
    paired={}
    for control in ('boundary_neutral','guide'):
        controls={r['task']:r for r in rows if r['arm']==control and 'result' in r
                  and r['result']['exception'] is None and r['result']['reward'] is not None}
        common=[r for r in rows if r['arm']=='boundary_value' and r['task'] in controls
                and 'result' in r and r['result']['exception'] is None and r['result']['reward'] is not None]
        totals=lambda chosen:dict(input=sum(r['result']['n_input_tokens'] for r in chosen),
            cache=sum(r['result']['n_cache_tokens'] for r in chosen),
            output=sum(r['result']['n_output_tokens'] for r in chosen))
        method_usage=totals(common);control_usage=totals([controls[r['task']] for r in common])
        paired[control]=dict(common_scored=len(common),
            method_passed=sum(r['result']['reward']==1 for r in common),
            control_passed=sum(controls[r['task']]['result']['reward']==1 for r in common),
            method_usage=method_usage,control_usage=control_usage,
            output_ratio=method_usage['output']/control_usage['output'] if control_usage['output'] else None,
            gains=[r['task'] for r in common if r['result']['reward']==1 and controls[r['task']]['result']['reward']==0],
            losses=[r['task'] for r in common if r['result']['reward']==0 and controls[r['task']]['result']['reward']==1])
    out=dict(at=datetime.now(timezone.utc).isoformat(),
        scheduler_alive=alive(manifest.get('scheduler_pid'),b'scripts.run_research_action_boundary_mh'),
        host_slot_available={str(h):host_ready(h) for h in (145,152)},
        summary=summary,paired=paired,cells=rows,
        interpretation='Development tasks only. Token categories are unpriced; '
          'common caps do not imply matched realized cost or held-out benefit.')
    p=ROOT/'artifacts/research_action_boundary_v2_progress_20261011.json'
    p.write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({k:v for k,v in out.items() if k!='cells'}))


if __name__=='__main__':main()
