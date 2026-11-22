"""All original8 paired official rewards, cost completeness and2I/O controls."""
import argparse
from datetime import datetime,timezone
import json
import math
import random
from pathlib import Path

ROOT=Path('/cpfs01/pnx/power_agent')


def comparison(groups,control):
    rows=[]
    for (task,seed),group in groups.items():
        if control not in group:continue
        a=group['feedback']['official_reward'];b=group[control]['official_reward']
        rows.append(dict(task=task,seed=seed,feedback=a,control=b,delta=a-b if a is not None and b is not None else None))
    wins=sum(r['delta']==1 for r in rows);losses=sum(r['delta']==-1 for r in rows);n=wins+losses
    p=min(1,2*sum(math.comb(n,k)for k in range(min(wins,losses)+1))/2**n)if n else 1
    result=dict(paired=rows,registered_pairs=len(rows),unknown_pairs=sum(r['delta']is None for r in rows),
        feedback_success=sum(r['feedback']==1 for r in rows),control_success=sum(r['control']==1 for r in rows),
        wins=wins,losses=losses,exact_discordance_two_sided_p=p,
        p_scope='Known paired grades only; unknown outcomes retained separately; no acceptance with unknown pairs.')
    if rows and all(r['delta']is not None for r in rows):
        by_task={}
        for row in rows:by_task.setdefault(row['task'],[]).append(row['delta'])
        means=[sum(values)/len(values)for values in by_task.values()]
        rng=random.Random(2026104901)
        draws=sorted(sum(rng.choice(means)for _ in means)/len(means)for _ in range(20000))
        result.update(mean_paired_gain=sum(r['delta']for r in rows)/len(rows),
            task_cluster_percentile95=[draws[499],draws[19499]],task_clusters=len(means),
            cluster_bootstrap_scope='Resample original task groups, retain all seed-pairs within task; Two eligible development task clusters only; bootstrap is descriptive, no generalization.',
            primary_remains_all_paired_official_rewards=True)
    return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--round',default='50');args=parser.parse_args()
    suffix=f'round{args.round}_20261013'
    queue=json.loads((ROOT/f'artifacts/informative_reference_owned_queue_{suffix}.json').read_text())
    rows=[];groups={}
    for row in queue['rows']:
        p=Path(row['outcome']);d=json.loads(p.read_text())if p.exists()else{}
        refs=(d.get('reference_observation')or{}).get('records',[])
        checks=(d.get('public_oracle')or{}).get('records',[])
        audit=d.get('final_source_audit')or{}
        info=dict(task=row['task'],seed=row['seed'],arm=row['arm'],outcome=row['outcome'],phase=d.get('phase'),
            official_reward=d.get('effective_official_reward'),direct_action_mode=d.get('direct_action_mode'),
            returned_output_tokens=d.get('returned_output_tokens'),physical_RPC=d.get('physical_RPC'),
            physical_output_matches_charge=d.get('physical_output_matches_charge'),cleanup=d.get('cleanup_complete'),
            references=[{k:r.get(k)for k in ['status','sample_id','actor_output_tokens_at_measurement','feedback_visible','tested','projection','receipt_tokens']}for r in refs],
            candidate_checks=[{k:r.get(k)for k in ['status','sample_id','actor_output_tokens_at_check','feedback_visible']}for r in checks if r.get('candidate_ready')],
            final_source_audit=audit,
            measured_IO_exposed=any(r.get('feedback_visible')for r in refs),
            counterexample_exposed=any(r.get('feedback_visible')for r in checks))
        rows.append(info);groups.setdefault((row['task'],row['seed']),{})[row['arm']]=info
    result=dict(at=datetime.now(timezone.utc).isoformat(),phase=queue['phase'],rows=rows,
        minimal_vs_original_projection=comparison(groups,'baseline'),minimal_visible_vs_withheld=comparison(groups,'withheld'),
        all_completed=all(r['phase']=='native_trial_finalized'for r in rows),
        all_cleaned=all(r['cleanup']for r in rows),all_charge_verified=all(r['physical_output_matches_charge']for r in rows),
        total_known_physical_output=sum((r['physical_RPC']or{}).get('known_output_tokens',0)for r in rows),
        Fable_calls=0,no_eight_or_89task_generalization_or_novelty_claim=True,screen_not_acceptance=True)
    (ROOT/f'artifacts/informative_reference_final_analysis_{suffix}.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items()if k!='rows'}))


if __name__=='__main__':main()
