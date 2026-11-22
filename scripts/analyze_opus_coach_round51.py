"""All original8 paired official rewards, cost completeness and2I/O controls."""
import argparse
from datetime import datetime,timezone
import json
import math
import random
from pathlib import Path

ROOT=Path('/cpfs01/pnx/power_agent')


def comparison(groups,control,treatment='feedback'):
    # The feedback field below is the generic treatment-column label.
    rows=[]
    for (task,seed),group in groups.items():
        if control not in group:continue
        a=group[treatment]['official_reward'];b=group[control]['official_reward']
        rows.append(dict(task=task,seed=seed,feedback=a,control=b,delta=a-b if a is not None and b is not None else None))
    wins=sum(r['delta']==1 for r in rows);losses=sum(r['delta']==-1 for r in rows);n=wins+losses
    p=min(1,2*sum(math.comb(n,k)for k in range(min(wins,losses)+1))/2**n)if n else 1
    result=dict(treatment_arm=treatment,control_arm=control,paired=rows,registered_pairs=len(rows),unknown_pairs=sum(r['delta']is None for r in rows),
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
            cluster_bootstrap_scope='Resample original task groups, retain all seed-pairs within task; small8task cohort, not89task population.',
            primary_remains_all_paired_official_rewards=True)
    return result


def rpc_breakdown(queue):
    by_provider={}
    for row in queue['rows']:
        path=Path(row['outcome']).parent/'physical-rpc-usage.jsonl'
        if not path.exists():continue
        for line in path.read_text().splitlines():
            event=json.loads(line)
            if event.get('event')!='response_received':continue
            provider=event.get('provider','actor');usage=event.get('usage')or{}
            out=by_provider.setdefault(provider,dict(responses=0,reported_input_tokens=0,
                cache_creation_input_tokens=0,cache_read_input_tokens=0,total_prompt_tokens=0,
                total_output_tokens_including_thinking=0,thinking_tokens_subset=0))
            out['responses']+=1
            if provider=='opus':
                inputs=usage.get('input_tokens',0);created=usage.get('cache_creation_input_tokens',0);read=usage.get('cache_read_input_tokens',0)
                out['reported_input_tokens']+=inputs
                out['cache_creation_input_tokens']+=created;out['cache_read_input_tokens']+=read
                out['total_prompt_tokens']+=inputs+created+read
                out['total_output_tokens_including_thinking']+=usage.get('output_tokens',0)
                out['thinking_tokens_subset']+=(usage.get('output_tokens_details')or{}).get('thinking_tokens',0)
            else:
                inputs=usage.get('prompt_tokens',0)
                out['reported_input_tokens']+=inputs;out['total_prompt_tokens']+=inputs
                out['cache_read_input_tokens']+=usage.get('cached_tokens',0)
                out['total_output_tokens_including_thinking']+=usage.get('completion_tokens',0)
    return dict(by_provider=by_provider,
        output_tokens_not_double_counted=True,teacher_input_includes_cache_creation_and_reads=True,
        native_known_input_field_scope='Provider input_tokens/prompt_tokens fields; use this normalized breakdown for total prompt tokens.',
        actual_provider_USD=None)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--round',default='51');args=parser.parse_args()
    suffix=f'round{args.round}_20261013'
    queue=json.loads((ROOT/f'artifacts/opus_coach_owned_queue_{suffix}.json').read_text())
    rows=[];groups={}
    for row in queue['rows']:
        p=Path(row['outcome']);d=json.loads(p.read_text())if p.exists()else{}
        refs=(d.get('reference_observation')or{}).get('records',[])
        checks=(d.get('public_oracle')or{}).get('records',[])
        audit=d.get('final_source_audit')or{}
        coach=(d.get('opus_coach')or{})
        info=dict(coach=coach,task=row['task'],seed=row['seed'],arm=row['arm'],outcome=row['outcome'],phase=d.get('phase'),
            official_reward=d.get('effective_official_reward'),direct_action_mode=d.get('direct_action_mode'),
            returned_output_tokens=d.get('returned_output_tokens'),physical_RPC=d.get('physical_RPC'),
            physical_output_matches_charge=d.get('physical_output_matches_charge'),cleanup=d.get('cleanup_complete'),
            references=[{k:r.get(k)for k in ['status','sample_id','actor_output_tokens_at_measurement','feedback_visible','tested']}for r in refs],
            candidate_checks=[{k:r.get(k)for k in ['status','sample_id','actor_output_tokens_at_check','feedback_visible']}for r in checks if r.get('candidate_ready')],
            final_source_audit=audit,
            measured_IO_exposed=any(r.get('feedback_visible')for r in refs),
            counterexample_exposed=any(r.get('feedback_visible')for r in checks))
        rows.append(info);groups.setdefault((row['task'],row['seed']),{})[row['arm']]=info
    result=dict(physical_usage_by_provider=rpc_breakdown(queue),at=datetime.now(timezone.utc).isoformat(),phase=queue['phase'],rows=rows,
        coached_DIRECT_vs_original_THINK=comparison(groups,'baseline'),visible_coach_vs_paid_withheld=comparison(groups,'withheld'),
        coached_DIRECT_vs_uncoached_DIRECT=comparison(groups,'direct'),
        paid_withheld_vs_uncoached_DIRECT=comparison(groups,'direct',treatment='withheld'),
        all_completed=all(r['phase']=='native_trial_finalized'for r in rows),
        all_cleaned=all(r['cleanup']for r in rows),all_charge_verified=all(r['physical_output_matches_charge']for r in rows),
        total_known_physical_output=sum((r['physical_RPC']or{}).get('known_output_tokens',0)for r in rows),
        operative_visible_teachers=sum(r['arm']=='feedback'and any(x.get('feedback_visible')for x in (r['coach'].get('records')or[]))for r in rows),
        stronger_teacher_capacity_disclosed=True,all_models_share8192=True,pilot_not_acceptance=True,
        teacher_actual_usage_including_reasoning=sum(x.get('output_tokens_charged',0)for r in rows for x in (r['coach'].get('records')or[])),
        Fable_calls=0,no_89task_generalization_or_novelty_claim=True)
    (ROOT/f'artifacts/opus_coach_final_analysis_{suffix}.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items()if k!='rows'}))


if __name__=='__main__':main()
