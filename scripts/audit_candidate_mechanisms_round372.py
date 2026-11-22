"""Audit observed interventions on every candidate win and loss, without rollout selection."""
from collections import Counter
from datetime import datetime,timezone
import json
from pathlib import Path

ROOT=Path('/cpfs01/pnx/power_agent')
R=ROOT/'artifacts/progress_exploration_round355_20261025'


def load(path):
    return json.loads(Path(path).read_text())


def main():
    plan=load(R/'plan.json')
    anchor=load(plan['control_source'])['scores']
    static=load(R/'jobs/26_fixed_t080_p050_s111/terminal_scores.json')['scores']
    candidates=[]
    for job_id in ['19_action_presence025_s111','38_typed_adaptive_stall_s111']:
        job=next(j for j in plan['jobs'] if j['id']==job_id)
        cache=load(R/'jobs'/job_id/'terminal_scores.json')
        scores=cache['scores']
        common=sorted(set(scores)&set(anchor)&set(static))
        rows=[]
        nominal=dict(temperature=job['recipe']['thought_temperature'],
                     presence_penalty=job['recipe']['thought_presence'],top_p=.95,top_k=20)
        for task in common:
            outcome=load(cache['selected_outcomes'][task])
            metadata=outcome['actor_metadata']['metadata']
            observations=metadata.get('progress_sampling_round355',{}).get('observations',[])
            phases=metadata['registered_sampling_round335']['phases']
            actual=[p for p in phases if p.get('returned_tokens',0)>0]
            changed=[p for p in actual if any(p['parameters'].get(k,v)!=v for k,v in nominal.items())]
            replies=Counter(p['reply_serial'] for p in actual)
            group=('beats_both' if scores[task]>max(anchor[task],static[task]) else
                   'loses_to_either' if scores[task]<max(anchor[task],static[task]) else 'other')
            rows.append(dict(task=task,candidate=scores[task],fixed_explore=anchor[task],fixed_t080_p050=static[task],
                group=group,public_cycles=len(observations),active_cycles=sum(o['active'] for o in observations),
                error_kinds=dict(Counter(o.get('detected_error_kind') or 'none' for o in observations)),
                changed_stages=len(changed),changed_phase_types=dict(Counter(p['phase'] for p in changed)),
                split_replies=sum(n>1 for n in replies.values()),
                intervention_observed=bool(changed) or bool(job['recipe'].get('always_split') and any(n>1 for n in replies.values())),
                actual_resources_verified=outcome['actual_resources_verified'],
                official_verifier=outcome['original_official_verifier'],
                selected_outcome=cache['selected_outcomes'][task]))
        wins=[x for x in rows if x['group']=='beats_both']
        losses=[x for x in rows if x['group']=='loses_to_either']
        candidates.append(dict(id=job_id,common_n=len(common),
            passed=sum(x['candidate'] for x in rows),fixed_explore_passed=sum(x['fixed_explore'] for x in rows),
            static_passed=sum(x['fixed_t080_p050'] for x in rows),
            wins_against_both=len(wins),wins_with_observed_intervention=sum(x['intervention_observed'] for x in wins),
            wins_without_observed_intervention=[x['task'] for x in wins if not x['intervention_observed']],
            losses_to_either=len(losses),losses_with_observed_intervention=sum(x['intervention_observed'] for x in losses),
            tasks=rows))
    result=dict(at=datetime.now(timezone.utc).isoformat(),candidates=candidates,
        notes=['Descriptive trajectory audit; an intervention on a winning path is not causal proof.',
               'All common tasks and both wins and losses are retained.',
               'Unchanged-policy wins cannot substantiate the adaptive mechanism.',
               'Validation and matched conditional-reset ablations are still needed if full results are promising.'])
    (R/'candidate_mechanism_audit_round372.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(at=result['at'],candidates=[{k:v for k,v in x.items() if k!='tasks'} for x in candidates])))


if __name__=='__main__':
    main()
