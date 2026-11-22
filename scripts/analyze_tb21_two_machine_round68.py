"""Paired real-task scores, separate uncertainty and complete physical costs."""
from collections import Counter
import argparse
from datetime import datetime,timezone
import json
import math
from pathlib import Path
import random
import time

ROOT=Path('/cpfs01/pnx/power_agent')


def outcome(row):
    path=Path(row['outcome'])
    if not path.exists():return None
    data=json.loads(path.read_text())
    return data if data.get('phase')=='terminal'else None


def comparison(pairs,registered):
    valid=[(a,b)for a,b in pairs if a.get('raw_reward')in(0,1)and b.get('raw_reward')in(0,1)and all(x.get('actual_resources_verified')and x.get('output_charge_verified')and x.get('cleanup_complete')for x in(a,b))]
    differences=[int(a['raw_reward'])-int(b['raw_reward'])for a,b in valid]
    wins=differences.count(1);losses=differences.count(-1);discordant=wins+losses
    p=min(1.,2*sum(math.comb(discordant,k)for k in range(min(wins,losses)+1))/2**discordant)if discordant else 1.
    ci=None
    if differences:
        rng=random.Random(2026106808)
        samples=sorted(sum(rng.choices(differences,k=len(differences)))/len(differences)for _ in range(10000))
        ci=[samples[249],samples[9749]]
    return dict(registered_pairs=registered,completed_pairs=len(pairs),evaluable_pairs=len(valid),wins=wins,losses=losses,method_successes=sum(a['raw_reward']==1 for a,b in valid),control_successes=sum(b['raw_reward']==1 for a,b in valid),net_successes=wins-losses,exact_discordance_p=p,task_bootstrap_95=ci,incomplete=len(valid)<registered,uncertainty_is_descriptive_development_screen=True)


def main():
    manifest=json.loads((ROOT/'artifacts/tb21_two_machine_manifest_round68_20261013.json').read_text())
    quality=json.loads((ROOT/'artifacts/tb21_author_success_manifest_round69_20261013.json').read_text())
    rows=[r for r in manifest['rows']if r['stage']=='screen12']+quality['rows']
    records={(r['task'],r['arm']):outcome(r)for r in rows}
    arms=list(manifest['arms'])+['ratio128_author_success']
    summary=dict(at=datetime.now(timezone.utc).isoformat(),tasks=manifest['tasks'],registered_tasks=12,registered_method_rows=84,new_screen_actor_runs=78,arms={},comparisons={},method_exceeds_base_confirmed=False,Fable_calls=0,provider_USD=None,compiler_cost_separate=True,actual_generation_limit_per_run=16384,equal_output_cap_is_not_equal_FLOPs_or_input_cost=True,model='Qwen/Qwen3.6-35B-A3B',local_TP4_remote_TP8_pairing_within_host=True,all12_tasks_in_fixed_denominator=True,results_not_untouched_holdout=True)
    for arm in arms:
        finished=[d for(t,a),d in records.items()if a==arm and d]
        summary['arms'][arm]=dict(completed=len(finished),observed_successes=sum(d.get('raw_reward')==1 for d in finished),unknown_rewards=sum(d.get('raw_reward')is None for d in finished),remaining=12-len(finished),physical_output=sum(d.get('physical_RPC',{}).get('known_output_tokens',0)for d in finished),physical_input=sum(d.get('physical_RPC',{}).get('known_input_tokens',0)for d in finished),wall_seconds=sum(d.get('seconds',0)for d in finished),output_charge_unverified=sum(not d.get('output_charge_verified')for d in finished),resource_unverified=sum(not d.get('actual_resources_verified')for d in finished),cleanup_unverified=sum(not d.get('cleanup_complete')for d in finished),MH_updates=sum(len((d.get('actor_metadata')or{}).get('metadata',{}).get('tb21_round61',{}).get('local_prefix_records',[]))for d in finished))
        if arm=='base':continue
        controls=['base']
        if arm.startswith('ratio128'):controls+=['prefill','prefill_mh128']
        if arm=='ratio128_author_success':controls+=['ratio128']
        for control in controls:
            pairs=[(records[t,arm],records[t,control])for t in manifest['tasks']if records.get((t,arm))and records.get((t,control))]
            summary['comparisons'][arm+'_vs_'+control]=comparison(pairs,12)
    qual=[]
    for row in manifest['rows']:
        if row['stage']!='qualification':continue
        d=outcome(row)
        if d:
            qual.append(dict(arm=row['arm'],endpoint=row['endpoint'],reward=d.get('raw_reward'),output=d.get('output_charge'),resources=d.get('actual_resources_verified'),billing=d.get('output_charge_verified'),cleaned=d.get('cleanup_complete'),reused_common_base=row.get('reused_common_base_qualification',False)))
    summary['mechanical_qualifications']=qual
    summary['exploratory_net_positive_methods']=[arm for arm in arms if arm!='base'and not summary['comparisons'][arm+'_vs_base']['incomplete']and summary['comparisons'][arm+'_vs_base']['net_successes']>0]
    path=ROOT/'artifacts/tb21_two_machine_complete_audit_round68_20261013.json'
    path.write_text(json.dumps(summary,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps(dict(qualifications=qual,arms=summary['arms'],positive_methods=summary['exploratory_net_positive_methods'])))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--watch-pid',type=int);parser.add_argument('--quality-pid',type=int);args=parser.parse_args()
    if not args.watch_pid:main()
    else:
        while True:
            main()
            alive=[]
            for pid in(args.watch_pid,args.quality_pid):
                path=Path(f'/proc/{pid}/stat')
                alive.append(path.exists()and path.read_text().rsplit(')',1)[1].split()[0]!='Z')
            if not any(alive):break
            time.sleep(30)
