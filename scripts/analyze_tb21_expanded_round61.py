"""Read-only paired success, actual compute, and uncertainty for the screen."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import random

ROOT=Path('/cpfs01/pnx/power_agent')


def outcomes(manifest):
    result={}
    for row in manifest['rows']:
        path=Path(row['outcome'])
        if path.exists():
            data=json.loads(path.read_text())
            if data.get('phase')=='terminal':
                result[row['task'],row['arm'],row['seed']]=data
    return result


def comparison(data, method, control, tasks, seed):
    pairs=[]
    for task in tasks:
        a=data.get((task,method,seed));b=data.get((task,control,seed))
        if a is not None and b is not None:
            pairs.append((task,a,b))
    deltas=[a['observed_success']-b['observed_success']for _,a,b in pairs]
    wins=sum(x>0 for x in deltas);losses=sum(x<0 for x in deltas);n=wins+losses
    p=min(1.,2*sum(math.comb(n,k)for k in range(min(wins,losses)+1))/2**n) if n else 1.
    ci=None
    if deltas:
        rng=random.Random(2026106105)
        means=sorted(sum(rng.choices(deltas,k=len(deltas)))/len(deltas)for _ in range(10000))
        ci=[means[249],means[9749]]
    return dict(method=method,control=control,registered_tasks=len(tasks),completed_pairs=len(pairs),
        method_successes=sum(a['observed_success']for _,a,b in pairs),
        control_successes=sum(b['observed_success']for _,a,b in pairs),
        wins=wins,losses=losses,ties=len(pairs)-n,
        mean_paired_gain=sum(deltas)/len(deltas)if deltas else None,
        task_bootstrap95=ci,exact_discordance_p=p,
        method_actual_output=sum(a.get('physical_RPC',{}).get('known_output_tokens',0)for _,a,b in pairs),
        control_actual_output=sum(b.get('physical_RPC',{}).get('known_output_tokens',0)for _,a,b in pairs),
        unknown_reward_pairs=sum(a.get('raw_reward')is None or b.get('raw_reward')is None for _,a,b in pairs),
        unknown_output_pairs=sum(not a.get('output_charge_verified')or not b.get('output_charge_verified')for _,a,b in pairs),
        incomplete_cleanup_pairs=sum(not a.get('cleanup_complete')or not b.get('cleanup_complete')for _,a,b in pairs),
        comparison_complete=len(pairs)==len(tasks),
        incomplete_comparison_not_method_acceptance=len(pairs)!=len(tasks))


def main():
    m=json.loads((ROOT/'artifacts/tb21_expanded_manifest_round61_20261013.json').read_text())
    data=outcomes(m);seed=m['rows'][0]['seed'];summary={}
    for arm in m['arms']:
        rows=[v for (task,a,s),v in data.items()if a==arm and s==seed]
        summary[arm]=dict(completed=len(rows),successes=sum(v['observed_success']for v in rows),
            actual_output=sum(v.get('physical_RPC',{}).get('known_output_tokens',0)for v in rows),
            actual_input=sum(v.get('physical_RPC',{}).get('known_input_tokens',0)for v in rows),
            known_charge=sum(v.get('output_charge_verified',False)for v in rows),
            ordinary_or_infrastructure_exceptions=dict(Counter((v.get('original_exception')or{}).get('exception_type','none')for v in rows)),
            local_MH_updates=sum(len((v.get('actor_metadata')or{}).get('metadata',{}).get('tb21_round61',{}).get('local_prefix_records',[]))for v in rows),
            local_MH_accepts=sum(x.get('accepted',False)for v in rows for x in (v.get('actor_metadata')or{}).get('metadata',{}).get('tb21_round61',{}).get('local_prefix_records',[])))
    report=dict(at=datetime.now(timezone.utc).isoformat(),completed_arm_totals_not_paired_scores=summary,
        screen24_vs_base={a:comparison(data,a,'base',m['screen_tasks'],seed)for a in m['arms']if a!='base'},
        screen24_vs_DIRECT={a:comparison(data,a,'direct',m['screen_tasks'],seed)for a in m['arms']if a not in('base','direct')},
        full89_vs_base={a:comparison(data,a,'base',m['all_tasks'],seed)for a in m['arms']if a!='base'},
        seed_confirmation89_vs_base={a:comparison(data,a,'base',m['all_tasks'],seed+1)for a in m['arms']if a!='base'},
        no_unmatched_arm_success_rate_comparison=True,
        CI_scope='Whole task pairs within the reported fixed cohort; incomplete cohorts are descriptive and may be systematically incomplete.',
        unknown_rewards_count_as_non_success_but_do_not_prove_model_quality=True,
        retrospective_task_split_is_not_untouched_holdout=True,provider_and_VM_USD=None,Fable_calls=0)
    path=ROOT/'artifacts/tb21_command_prefix_manifest_round62_20261013.json'
    if path.exists():
        extra=json.loads(path.read_text());joint=dict(data,**{})
        joint.update(outcomes(extra))
        report['command_prefix_variant']={control:comparison(joint,'prefill_mh128',control,extra['tasks'],extra['seed'])for control in ('base','prefill','mh128')}
    output=ROOT/'artifacts/tb21_expanded_pair_cost_audit_round61_20261013.json'
    temp=output.with_suffix('.tmp');temp.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');temp.replace(output)
    print(json.dumps(dict(completed=sum(x['completed']for x in summary.values()),
        paired_vs_base={a:r['completed_pairs']for a,r in report['screen24_vs_base'].items()},output=str(output))))


if __name__=='__main__':
    main()
