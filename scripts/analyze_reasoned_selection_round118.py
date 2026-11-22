"""Selection gains, position dependence and actual reasoning costs."""
from datetime import datetime,timezone
import json
import math
from pathlib import Path
from statistics import median
import sys

ROOT=Path('/cpfs01/pnx/power_agent')
sys.path.insert(0,str(ROOT))
from scripts.summarize_historical_validation_round112 import paired_summary
SOURCE=ROOT/'artifacts/historical_selection_round108_20261015'
OUT=ROOT/'artifacts/reasoned_selection_comparison_round118_20261015.json'


def experiment_result(path):
    labels={r['candidate_id']:r for r in json.loads((path/'analysis_labels.json').read_text())['records']}
    pairs=json.loads((path/'analysis_pairs.json').read_text())['pairs']
    raw={v:{p.stem:json.loads(p.read_text()) for p in (path/'scores'/v).glob('*.json')}
         for v in ('pair_reasoned','pair_reasoned_reversed')}
    rows=[]
    for pair in pairs:
        row=dict(task=pair['task'],cohort=pair['cohort'],pair_id=pair['pair_id'],
                 base_candidate=pair['base'],method_candidate=pair['method'],
                 prior_development_split=pair.get('split'),
                 base_reward=labels[pair['base']]['reward'],method_reward=labels[pair['method']]['reward'],
                 oracle=max(labels[pair['base']]['reward'],labels[pair['method']]['reward']),choices={})
        for variant in raw:
            r=raw[variant].get(pair['pair_id'],{})
            if r.get('phase')!='complete':continue
            if r.get('verdict_valid'):
                chosen=r['candidate_order'][0 if r['verdict']['choice']=='A' else 1]
                position=r['verdict']['choice'];fallback=False
            else:
                chosen=pair['base'];position=None;fallback=True
            row['choices'][variant]=dict(candidate=chosen,reward=labels[chosen]['reward'],
                                        selected_position=position,invalid_fallback_to_base=fallback,
                                        p_method=(r['verdict']['p_A_better'] if r['candidate_order'][0]==pair['method']
                                                  else 1-r['verdict']['p_A_better']) if not fallback else None)
        if len(row['choices'])==2:
            a,b=[row['choices'][v] for v in raw]
            row['both_verdicts_valid']=not a['invalid_fallback_to_base'] and not b['invalid_fallback_to_base']
            row['order_consistent']=a['candidate']==b['candidate']
            chosen=a['candidate'] if row['order_consistent'] else pair['base']
            row['consensus_else_base_reward']=labels[chosen]['reward']
            probabilities=[c['p_method'] for c in row['choices'].values()]
            probability=sum(probabilities)/2 if all(p is not None for p in probabilities) else None
            row['symmetric_method_probability']=probability
            chosen=pair['method'] if probability is not None and probability>.5 else pair['base']
            row['symmetric_probability_else_base_reward']=labels[chosen]['reward']
        rows.append(row)
    summaries={}
    for cohort in ('r90','r95'):
        relevant=[r for r in rows if r['cohort']==cohort]
        summary=dict(planned_pairs=len(relevant))
        for variant in raw:
            scored=[r for r in relevant if variant in r['choices']]
            d=paired_summary([r['choices'][variant]['reward'] for r in scored],[r['base_reward'] for r in scored])
            d.update(returned_verdicts=len(scored),valid_verdicts=sum(not r['choices'][variant]['invalid_fallback_to_base'] for r in scored),
                     complete_scope=len(scored)==len(relevant),
                     oracle_successes=sum(r['oracle'] for r in scored),
                     retained_base=sum(r['choices'][variant]['candidate']==r['base_candidate'] for r in scored),
                     switched_from_base=sum(r['choices'][variant]['candidate']!=r['base_candidate'] for r in scored),
                     reward_neutral_switches=sum(r['choices'][variant]['candidate']!=r['base_candidate']
                                                and r['base_reward']==r['method_reward'] for r in scored))
            summary[variant]=d
            # If both stored candidates have the same official outcome, a
            # pending judge cannot change selected success. Bound outcomes
            # without inventing its choice, verdict, latency or token usage.
            lower,upper=[],[]
            for r in relevant:
                if variant in r['choices']:
                    lo=hi=r['choices'][variant]['reward']
                else:
                    lo=min(r['base_reward'],r['method_reward'])
                    hi=max(r['base_reward'],r['method_reward'])
                lower.append(lo);upper.append(hi)
            identified=lower==upper
            d['whole_scope_outcome_bounds']=dict(
                planned_tasks=len(relevant),base_successes=sum(r['base_reward'] for r in relevant),
                selected_successes_lower=sum(lower),selected_successes_upper=sum(upper),
                outcome_identified=identified,
                unreturned_verdicts=len(relevant)-len(scored),
                unreturned_with_different_candidate_outcomes=sum(
                    variant not in r['choices'] and r['base_reward']!=r['method_reward'] for r in relevant),
                rationale='Equal-outcome candidates fix reward but not the pending judge choice or its cost.')
            if identified:
                d['whole_scope_outcome_bounds']['paired_summary']=paired_summary(
                    lower,[r['base_reward'] for r in relevant])
            observed_wins=sum(r['choices'][variant]['reward']>r['base_reward'] for r in scored)
            observed_losses=sum(r['choices'][variant]['reward']<r['base_reward'] for r in scored)
            possible_wins=sum(variant not in r['choices'] and r['base_reward']<r['method_reward'] for r in relevant)
            possible_losses=sum(variant not in r['choices'] and r['base_reward']>r['method_reward'] for r in relevant)
            positive_ps=[]
            for wins in range(observed_wins,observed_wins+possible_wins+1):
                for losses in range(observed_losses,observed_losses+possible_losses+1):
                    if wins<=losses:continue
                    count=wins+losses
                    positive_ps.append(min(1.,2*sum(math.comb(count,i) for i in range(losses+1))/2**count))
            d['whole_scope_outcome_bounds']['statistical_completion_bounds']=dict(
                wins_min=observed_wins,wins_max=observed_wins+possible_wins,
                losses_min=observed_losses,losses_max=observed_losses+possible_losses,
                minimum_two_sided_p_with_positive_gain=min(positive_ps) if positive_ps else None,
                positive_gain_p_at_most_0_05_possible=bool(positive_ps and min(positive_ps)<=.05),
                scope='Enumerate every possible pending win/loss count; no pending judge choice is imputed. Non-significance is not equivalence.')
        both=[r for r in relevant if 'order_consistent' in r]
        mixed=[r for r in both if r['base_reward']!=r['method_reward']]
        valid_both=[r for r in both if r['both_verdicts_valid']]
        valid_mixed=[r for r in mixed if r['both_verdicts_valid']]
        summary['order_check']=dict(both_orders_returned=len(both),consistent=sum(r['order_consistent'] for r in both),
                                    mixed_outcome_pairs=len(mixed),mixed_outcome_consistent=sum(r['order_consistent'] for r in mixed),
                                    both_valid_verdicts=len(valid_both),valid_verdicts_consistent=sum(r['order_consistent'] for r in valid_both),
                                    valid_mixed_pairs=len(valid_mixed),valid_mixed_consistent=sum(r['order_consistent'] for r in valid_mixed),
                                    always_base_agreement=len(both),
                                    scope='Operational agreement includes declared fallbacks; valid-only agreement measures returned model choices. Always-base is trivially 100% consistent.')
        summary['consensus_else_base']=paired_summary([r['consensus_else_base_reward'] for r in both],[r['base_reward'] for r in both])
        summary['symmetric_probability_else_base']=paired_summary(
            [r['symmetric_probability_else_base_reward'] for r in both],[r['base_reward'] for r in both])
        for name,key in [('consensus_else_base','consensus_else_base_reward'),
                         ('symmetric_probability_else_base','symmetric_probability_else_base_reward')]:
            def outcome_interval(r):
                if key in r:return r[key],r[key]
                # A returned base choice fixes consensus: agreement keeps base,
                # disagreement also falls back to base. No second verdict needed.
                if name=='consensus_else_base' and any(
                        c['candidate']==r['base_candidate'] for c in r['choices'].values()):
                    return r['base_reward'],r['base_reward']
                if name=='symmetric_probability_else_base' and any(
                        c['invalid_fallback_to_base'] or c['p_method']==0 for c in r['choices'].values()):
                    return r['base_reward'],r['base_reward']
                return min(r['base_reward'],r['method_reward']),max(r['base_reward'],r['method_reward'])
            intervals=[outcome_interval(r) for r in relevant]
            lower=[x[0] for x in intervals];upper=[x[1] for x in intervals]
            bounds=dict(planned_tasks=len(relevant),selected_successes_lower=sum(lower),
                        selected_successes_upper=sum(upper),outcome_identified=lower==upper,
                        base_successes=sum(r['base_reward'] for r in relevant),
                        scope='Bound the registered rule using returned choices and candidate outcomes; no pending verdict or cost is invented.')
            if lower==upper:
                bounds['paired_summary']=paired_summary(lower,[r['base_reward'] for r in relevant])
            summary[name]['whole_scope_outcome_bounds']=bounds
        outside=[r for r in relevant if r['prior_development_split']!='development16'
                 and r['task']!='custom-memory-heap-crash']
        known=[]
        for r in outside:
            choice=r['choices'].get('pair_reasoned')
            if choice:
                known.append(choice['reward'])
            elif r['base_reward']==r['method_reward']:
                known.append(r['base_reward'])
            else:
                break
        subgroup=dict(tasks=len(outside),outcome_identified=len(known)==len(outside),
                      scope='Exclude the prior development16 and the inspected heap prompt-adaptation trigger; retrospective diagnostic subgroup.')
        if subgroup['outcome_identified']:
            subgroup['paired_summary']=paired_summary(known,[r['base_reward'] for r in outside])
        summary['forward_outside_prior_development_and_prompt_trigger']=subgroup
        summaries[cohort]=summary
    completed=[r for d in raw.values() for r in d.values() if r.get('phase')=='complete']
    ongoing=[r for d in raw.values() for r in d.values() if r.get('phase')=='submitted']
    errors=[r for d in raw.values() for r in d.values() if r.get('phase') not in ('complete','submitted')]
    costs=dict(completed_requests=len(completed),inflight_requests=len(ongoing),request_errors=len(errors),
               input_tokens=sum(r.get('prompt_tokens',0) for r in completed),
               output_tokens=sum(r.get('completion_tokens',0) for r in completed),
               output_cap_stops=sum(r.get('finish_reason',{}).get('type')=='length' for r in completed),
               invalid_verdicts=sum(not r.get('verdict_valid') for r in completed),
               maximum_returned_output_tokens=max((r.get('completion_tokens',0) for r in completed),default=0),
               request_elapsed_seconds_sum=sum(r.get('elapsed_sec',0) for r in completed),
               caveat='Elapsed sum includes queue/prefill; it is not GPU-seconds. Inflight/unreturned usage is not invented.')
    cap_outputs=sum(r.get('completion_tokens',0) for r in completed
                    if r.get('finish_reason',{}).get('type')=='length')
    costs.update(output_tokens_on_cap_stops=cap_outputs,
                 cap_stop_output_fraction=cap_outputs/costs['output_tokens'] if costs['output_tokens'] else None,
                 median_returned_output_tokens=median([r.get('completion_tokens',0) for r in completed]) if completed else None,
                 maximum_valid_verdict_output_tokens=max(
                     (r.get('completion_tokens',0) for r in completed if r.get('verdict_valid')),default=0))
    pair_by_id={pair['pair_id']:pair for pair in pairs}
    capped_outcomes={}
    for record in completed:
        if record.get('finish_reason',{}).get('type')!='length':continue
        pair=pair_by_id[record['identifier']]
        outcome=f"base={labels[pair['base']]['reward']},method={labels[pair['method']]['reward']}"
        group=capped_outcomes.setdefault(outcome,dict(requests=0,output_tokens=0))
        group['requests']+=1
        group['output_tokens']+=record['completion_tokens']
    costs['cap_stop_candidate_outcomes']=capped_outcomes
    costs['output_tokens_without_valid_verdict']=sum(
        record.get('completion_tokens',0) for record in completed if not record.get('verdict_valid'))
    return dict(source=str(path),summaries=summaries,costs=costs,pairs=rows,
                all_planned_responses_returned=len(completed)==2*len(pairs),
                selection_scope='Retrospective fixed candidate pool; no new online policy gain claim.')


def main():
    result=dict(at=datetime.now(timezone.utc).isoformat(),experiments={},
                analysis_decisions=dict(invalid_completed_verdict='retain base; no fallback for inflight/missing requests',
                    order_consensus='select agreement, otherwise retain base',
                    rationale='Operational fallback, not chosen from evaluation grades; report each order separately.',
                    statistical_scope='Per historical cohort, task-level exploratory intervals; no pooled independent-seed assumption.'))
    for name,path in [('original_reasoned',SOURCE),('binding_constraints',ROOT/'artifacts/contract_priority_selection_round115_20261015')]:
        if path.exists():result['experiments'][name]=experiment_result(path)
    temporary=OUT.with_suffix('.tmp');temporary.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');temporary.replace(OUT)
    for name,r in result['experiments'].items():
        print(name,r['costs'])
        for cohort,s in r['summaries'].items():
            print(cohort,{v:{k:d[k] for k in ['returned_verdicts','selected_successes','base_successes','complete_scope']}
                          for v,d in s.items() if v.startswith('pair_reasoned')},s['order_check'])


if __name__=='__main__':main()
