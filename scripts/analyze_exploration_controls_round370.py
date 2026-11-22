"""Compare all exploratory candidates with static and boundary-reset controls.

Every row uses common valid tasks/scenarios. Completion-time subsets and
post-selection p-values are descriptive, not independent validation.
"""
import csv
from datetime import datetime,timezone
import json
import math
from pathlib import Path
import sys

ROOT=Path('/cpfs01/pnx/power_agent')
sys.path.insert(0,str(ROOT))
TB=ROOT/'artifacts/progress_exploration_round355_20261025'
CLAW=ROOT/'artifacts/clawarena_phase_exploration_round367_20261025'


def load(path,default=None):
    return json.loads(path.read_text()) if path.exists() else default


def binary_pair(left,right,subset=None):
    tasks=sorted(set(left)&set(right)&(set(subset) if subset is not None else set(left)))
    wins=sum(left[t]>right[t] for t in tasks)
    losses=sum(left[t]<right[t] for t in tasks)
    discordant=wins+losses
    p=min(1.,2*sum(math.comb(discordant,k) for k in range(min(wins,losses)+1))/2**discordant)
    return dict(paired_units=len(tasks),left_passed=sum(left[t] for t in tasks),
        right_passed=sum(right[t] for t in tasks),wins=wins,losses=losses,
        delta_pp=100*sum(left[t]-right[t] for t in tasks)/len(tasks) if tasks else None,
        exact_two_sided_p_unadjusted=p if tasks else None,tasks=tasks)


def terminal_rows():
    plan=load(TB/'plan.json')
    scores={j['id']:{t:v for t,v in load(TB/'jobs'/j['id']/'terminal_scores.json',{}).get('scores',{}).items()
                     if t in j['tasks'] and v in (0,1)} for j in plan['jobs'] if j['seed']==111}
    controls={'fixed_explore':load(Path(plan['control_source']))['scores']}
    for job in plan['jobs']:
        if job['seed']==111 and (job['policy'].startswith('fixed_') or job['policy']=='split_fixed_control'):
            controls[job['policy']]=scores[job['id']]
    rows=[]
    for job in plan['jobs']:
        if job['seed']!=111 or not scores[job['id']]:
            continue
        for control,values in controls.items():
            if job['policy']==control or not values:
                continue
            for scope,subset in [('all_observed',None),('original_pilot',plan['pilot_tasks']),
                                 ('outside_pilot',set(plan['full_tasks'])-set(plan['pilot_tasks']))]:
                result=binary_pair(scores[job['id']],values,subset)
                if result['paired_units']:
                    rows.append(dict(benchmark='terminalbench',candidate=job['policy'],control=control,
                                     subset=scope,**result))
    return rows


def claw_rows():
    from scripts.explore_clawarena_phases_round367 import aggregate
    plan=load(CLAW/'plan.json')
    scores={p['name']:{} for p in plan['profiles'] if p.get('seed',111)==111}
    for case in plan['cases']:
        if case['profile'] not in scores:continue
        selected=load(CLAW/'cases'/case['id']/'selected.json')
        if selected is not None:
            scores[case['profile']][case['scenario']]=selected
    rows=[]
    for name,left in scores.items():
        for control in ['fixed_explore','split_fixed_control','fixed_t100_p025','fixed_t080_p050']:
            if name==control:
                continue
            right=scores[control]
            tasks=sorted(set(left)&set(right))
            if not tasks:
                continue
            a,b=aggregate([left[t] for t in tasks]),aggregate([right[t] for t in tasks])
            rows.append(dict(benchmark='clawarena',candidate=name,control=control,paired_units=len(tasks),
                left_round_passed=a['passed'],right_round_passed=b['passed'],rounds=a['rounds'],
                left_sms=a['sms'],right_sms=b['sms'],delta_sms_pp=100*(a['sms']-b['sms']),
                left_mqs=a['mqs'],right_mqs=b['mqs'],tasks=tasks))
    return rows


def main():
    tb,claw=terminal_rows(),claw_rows()
    folder=TB/'strong_control_comparisons_round370'
    folder.mkdir(exist_ok=True)
    for name,rows in [('terminal',tb),('clawarena',claw)]:
        if rows:
            with (folder/f'{name}.csv').open('w',encoding='utf-8-sig',newline='') as stream:
                writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader()
                writer.writerows(dict(r,tasks=json.dumps(r['tasks'])) for r in rows)
    report=dict(at=datetime.now(timezone.utc).isoformat(),terminal=tb,clawarena=claw,
        notes=['All rows use common first-valid grades, including zero.',
               'Incomplete coverage can favor fast tasks; these rows are not full-benchmark rankings.',
               'All seed111 tuning is exploratory. P-values are unadjusted and post-selection.',
               'A candidate must also beat the strongest static control in independent validation.',
               'split_fixed_control resets presence history; it is a real boundary intervention.'])
    (folder/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(at=report['at'],terminal_comparisons=len(tb),claw_comparisons=len(claw))))


if __name__=='__main__':
    main()
