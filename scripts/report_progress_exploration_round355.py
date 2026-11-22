"""Report valid grades, paired decoding cost and observed controller activity."""
import csv
import collections
from datetime import datetime, timezone
import json
from pathlib import Path

ROOT=Path('/cpfs01/pnx/power_agent')
R=ROOT/'artifacts/progress_exploration_round355_20261025'


def selected(folder):
    path=folder/'terminal_scores.json'
    if not path.exists():return {},{}
    data=json.loads(path.read_text())
    return data['scores'], {task:json.loads(Path(path).read_text())
                           for task,path in data.get('selected_outcomes',{}).items()}


def main():
    plan=json.loads((R/'plan.json').read_text())
    baseline_path=Path(plan['control_source'])
    base,base_outcomes=selected(baseline_path.parent)
    rows=[]
    for job in plan['jobs']:
        control_policy='fixed_explore'
        control,control_outcomes=base,base_outcomes
        if job['seed']!=111:
            control_policy=plan.get('validation_selection',{}).get('control_policy','fixed_explore')
            reference=next((j for j in plan['jobs'] if j['seed']==job['seed'] and j['policy']==control_policy),None)
            control,control_outcomes=selected(R/'jobs'/reference['id']) if reference else ({},{})
        scores,outcomes=selected(R/'jobs'/job['id'])
        scores={t:v for t,v in scores.items() if t in job['tasks'] and v in (0,1)}
        common=sorted(set(scores)&set(control))
        observations=[o for t in scores for o in (outcomes.get(t,{}).get('actor_metadata') or {}).get(
            'metadata',{}).get('progress_sampling_round355',{}).get('observations',[])]
        phases=[s for t in scores for s in (outcomes.get(t,{}).get('actor_metadata') or {}).get(
            'metadata',{}).get('registered_sampling_round335',{}).get('phases',[])]
        changed_tasks=set();anchor_changed_tasks=set();split_tasks=set()
        normal=dict(temperature=1.,presence_penalty=.5,top_p=.95,top_k=20)
        recipe=job.get('recipe',{})
        anchor=dict(normal,temperature=recipe.get('thought_temperature',1.),
                    presence_penalty=recipe.get('thought_presence',.5))
        for task in scores:
            task_phases=(outcomes.get(task,{}).get('actor_metadata') or {}).get('metadata',{}).get(
                'registered_sampling_round335',{}).get('phases',[])
            replies=collections.Counter()
            for stage in task_phases:
                if stage.get('returned_tokens',0)<=0:continue
                if any(stage.get('parameters',{}).get(k,v)!=v for k,v in normal.items()):changed_tasks.add(task)
                if any(stage.get('parameters',{}).get(k,v)!=v for k,v in anchor.items()):anchor_changed_tasks.add(task)
                serial=stage.get('reply_serial')
                if serial is not None:replies[serial]+=1
            if any(n>1 for n in replies.values()):split_tasks.add(task)
        def cost(source,tasks,key):
            return sum(source.get(t,{}).get('physical_RPC',{}).get(key,0) for t in tasks)
        passed=sum(scores.values())
        row=dict(id=job['id'],policy=job['policy'],seed=job['seed'],stage=job['stage'],state=job['state'],
            valid=len(scores),planned=len(job['tasks']),passed=passed,
            rate=passed/len(scores) if scores else None,
            complete=len(scores)==len(job['tasks']),paired_n=len(common),
            paired_control_policy=control_policy,
            method_paired_passes=sum(scores[t] for t in common) if common else None,
            control_paired_passes=sum(control[t] for t in common) if common else None,
            method_paired_known_output_tokens=cost(outcomes,common,'known_output_tokens') if common else None,
            control_paired_known_output_tokens=cost(control_outcomes,common,'known_output_tokens') if common else None,
            method_paired_native_requests=cost(outcomes,common,'requests') if common else None,
            control_paired_native_requests=cost(control_outcomes,common,'requests') if common else None,
            observed_action_cycles=len(observations),public_error_cycles=sum(o['public_error'] for o in observations),
            repeated_action_output_cycles=sum(o['repeated_action_output'] for o in observations),
            active_controller_cycles=sum(o['active'] for o in observations),
            recovery_generation_stages=sum(bool(s.get('recovery')) for s in phases),
            tasks_with_parameter_changes=len(changed_tasks),tasks_with_actual_stage_splitting=len(split_tasks),
            nominal_thought_temperature=anchor['temperature'],nominal_thought_presence=anchor['presence_penalty'],
            tasks_with_changes_from_own_anchor=len(anchor_changed_tasks),
            paired_wins_with_observed_intervention=sum(scores[t]>control[t] and t in changed_tasks|split_tasks for t in common),
            paired_wins_without_observed_intervention=sum(scores[t]>control[t] and t not in changed_tasks|split_tasks for t in common),
            unanswered_requests=cost(outcomes,scores,'requests')-cost(outcomes,scores,'responses'),
            paired_cost_accounting_complete=all(outcomes[t].get('output_charge_verified') and
                control_outcomes[t].get('output_charge_verified') for t in common) if common else None,
            all_selected_charges_verified=all(outcomes[t].get('output_charge_verified') for t in scores) if scores else None,
            all_selected_resources_verified=all(outcomes[t].get('actual_resources_verified') for t in scores) if scores else None)
        rows.append(row)
    report=dict(at=datetime.now(timezone.utc).isoformat(),conditions=rows,
        notes=['Incomplete-task results are descriptive and can favor fast tasks; do not rank complete-benchmark effectiveness from them.',
               'Cost comparisons use the same valid tasks and count selected first-valid rollouts, not all infrastructure attempts.',
               'Known output-token totals exclude unreturned requests cancelled at the official sampling deadline. Do not interpret them as complete cost when accounting is incomplete.',
               'A detected-error-free or repeated-output cycle is a public proxy, not a task-success label.',
               'A win without observed parameter/stage changes is not evidence of adaptive-method gain. An intervention on a winning trajectory alone is also not a causal proof.',
               'Presence state is request-local on all8 tested services (presence_scope_round369/summary.json). The split_fixed_control resets presence history at the natural thought boundary despite identical numeric parameters; it is a boundary-reset control, not an identical-distribution control.',
               'tasks_with_parameter_changes compares with T1/p.5; tasks_with_changes_from_own_anchor excludes merely choosing a different static base temperature. Validation requires intervention beyond the candidate anchor or observed always_split execution.',
               'All seed111 conditions are exploratory; independent validation is separately frozen after screening.',
               'No missing grades or infrastructure failures are converted to zero.'])
    temporary=R/'mechanism_report.tmp'
    temporary.write_text(json.dumps(report,indent=2)+'\n');temporary.replace(R/'mechanism_report.json')
    temporary=R/'conditions_report.tmp'
    with temporary.open('w',newline='',encoding='utf-8-sig') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    temporary.replace(R/'conditions_report.csv')
    print(json.dumps(dict(conditions=len(rows),valid=sum(r['valid'] for r in rows),
        observed_action_cycles=sum(r['observed_action_cycles'] for r in rows),
        active_controller_cycles=sum(r['active_controller_cycles'] for r in rows))))


if __name__=='__main__':main()
