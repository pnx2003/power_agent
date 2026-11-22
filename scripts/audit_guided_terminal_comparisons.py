"""Recorded completion transitions and generation ledgers, not counterfactual Q labels."""
import json
from collections import Counter,defaultdict
from pathlib import Path
from datetime import datetime,timezone

from scripts.run_research_expanded_boundary import ROOT


def complete_flag(message):
    content=message['content'];start=content.find('{')
    try:
        parsed,_=json.JSONDecoder().raw_decode(content[start:])
        flag=parsed.get('task_complete',False)
        if isinstance(flag,str):return flag.lower() in ('true','1','yes')
        return flag if isinstance(flag,bool) else None
    except (ValueError,AttributeError):
        return None


def main():
    m=json.loads((ROOT/'artifacts/research_expanded_boundary_launch_20261011.json').read_text())
    rows=[];totals=defaultdict(Counter)
    for cell in m['cells']:
        if cell['arm'] not in ['guided_pair_hard','anchored_guided_hard','completion_guided_hard']:continue
        paths=sorted(Path(cell['job']).glob('*/agent/cumulative_mcmc_events.jsonl'))
        if not paths:continue
        counts=Counter();ledger=None;final_summary=None;pending=None
        for line in paths[-1].open():
            event=json.loads(line);name=event['event']
            if name=='action_boundary_domain_frozen':pending=None
            elif name=='completion_gate_closed':counts['gate_closed']+=1
            elif name=='public_value_scored':counts['critic_batches']+=1
            elif name=='guided_pair_scoring_input':
                payload,_=json.JSONDecoder().raw_decode(event['scoring_prompt'].split('<|im_start|>user\n',1)[1])
                candidates=[payload[f'candidate_{label}_assistant_message_if_selected'] for label in ['A','B']]
                proposed=event['canonical_proposed_position']
                pending=(complete_flag(candidates[1-proposed]),complete_flag(candidates[proposed]))
                if event['identical_assistant_messages']:counts['identical_message_pairs']+=1
            elif name=='action_boundary_proposal' and pending is not None:
                current,proposed=pending;pending=None
                counts['recorded_comparison_decisions']+=1
                if current is None or proposed is None:counts['completion_flag_unknown']+=1;continue
                key=f'primary_{int(current)}_proposal_{int(proposed)}'
                counts[key]+=1
                if event['accepted']:counts[key+'_accepted']+=1
            elif name=='action_boundary_summary':
                ledger=event['generation_ledger'];final_summary=event
        row=dict(host=cell['host'],task=cell['task'],seed=cell['seed'],arm=cell['arm'],
            cohort=cell.get('evaluation_cohort'),job=cell['job'],counts=dict(counts),
            generation_ledger=ledger,action_summary=final_summary,completed_result=bool(cell.get('result')))
        rows.append(row)
        if cell.get('evaluation_cohort') in ['qwen35_second_seed_replication','completion_gate_second_seed_replication']:continue
        totals[cell['arm']].update(counts)
        if ledger:
            for key in ['attempts','accepted','invalid_proposals','timeouts']:
                totals[cell['arm']][key]+=final_summary[key]
            totals[cell['arm']]['incumbent_generated_tokens']+=ledger['incumbent_generated_tokens']
            totals[cell['arm']]['proposal_generated_tokens']+=ledger['proposal_generated_tokens']
    out=dict(at=datetime.now(timezone.utc).isoformat(),rows=rows,aggregate_original_slots={k:dict(v) for k,v in totals.items()},
        scope='Actual logged decisions and generated-token ledgers. Incomplete v13 rows may lack final ledgers. '
            'All second-seed repeats excluded from original-slot aggregates; all raw rows remain. '
            'A completion declaration is not verified task success, and a reopened response is not known to have lower true Q. '
            'Differences in overall generation reflect changed trajectories; no counterfactual savings or causal Q labels.')
    path=ROOT/'artifacts/guided_terminal_comparison_audit_20261011.json'
    path.write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(dict(at=out['at'],aggregate=out['aggregate_original_slots'])))


if __name__=='__main__':main()
