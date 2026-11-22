"""Preserve all registered pairs, budgets and operative counterexamples."""
import argparse
from datetime import datetime,timezone
import json
import math
from pathlib import Path

ROOT=Path('/cpfs01/pnx/power_agent')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--round',type=int,default=45)
    args=parser.parse_args();suffix=f'round{args.round}_20261012'
    queue=json.loads((ROOT/f'artifacts/public_oracle_owned_queue_{suffix}.json').read_text())
    rows=[];groups={}
    for row in queue['rows']:
        p=Path(row['outcome']);d=json.loads(p.read_text())if p.exists()else{}
        oracle=d.get('public_oracle',{});records=oracle.get('records',[])
        references=(d.get('reference_observation')or{}).get('records',[])
        info=dict(task=row['task'],seed=row['seed'],arm=row['arm'],official_reward=d.get('effective_official_reward'),
            outcome=row['outcome'],returned_output_tokens=d.get('returned_output_tokens'),physical_RPC=d.get('physical_RPC'),
            physical_output_matches_charge=d.get('physical_output_matches_charge'),cleanup_complete=d.get('cleanup_complete'),
            checks_attempted=oracle.get('attempts'),candidate_checks=sum(r.get('status')not in ['not_ready','same_version']for r in records),
            counterexamples_exposed=sum(r.get('feedback_visible',False)for r in records),
            reference_observations_exposed=sum(r.get('feedback_visible',False)for r in references),
            reference_statuses=[r.get('status')for r in references],
            final_source_audit=d.get('final_source_audit'),
            check_statuses=[r.get('status')for r in records if r.get('status')!='not_ready'],
            output_tokens_at_checks=[r.get('actor_output_tokens_at_check')for r in records if r.get('candidate_version')],
            source_records=[dict(sample_id=r.get('sample_id'),sources=r.get('candidate_sources'))for r in records if r.get('candidate_sources')])
        rows.append(info);groups.setdefault((row['task'],row['seed']),{})[row['arm']]=info
    pairs=[]
    for (task,seed),group in groups.items():
        a=group['feedback']['official_reward'];b=group['withheld']['official_reward']
        pairs.append(dict(task=task,seed=seed,feedback=a,withheld=b,delta=a-b if a is not None and b is not None else None,
            mechanism_exercised=(group['feedback']['counterexamples_exposed']+group['feedback']['reference_observations_exposed'])>0))
    wins=sum(r['delta']==1 for r in pairs);losses=sum(r['delta']==-1 for r in pairs);n=wins+losses
    p=min(1,2*sum(math.comb(n,k)for k in range(min(wins,losses)+1))/2**n)if n else 1
    result=dict(at=datetime.now(timezone.utc).isoformat(),phase=queue['phase'],rows=rows,paired=pairs,
        feedback_success=sum(r['feedback']==1 for r in pairs),withheld_success=sum(r['withheld']==1 for r in pairs),
        total_registered_pairs=len(pairs),unknown_pairs=sum(r['delta']is None for r in pairs),wins=wins,losses=losses,
        exact_discordance_two_sided_p=p,exposed_runs=sum(r['counterexamples_exposed']>0 for r in rows),
        exposed_successes=sum(r['counterexamples_exposed']>0 and r['official_reward']==1 for r in rows),
        initial_IO_exposed_runs=sum(r['reference_observations_exposed']>0 for r in rows),
        initial_IO_exposed_successes=sum(r['reference_observations_exposed']>0 and r['official_reward']==1 for r in rows),
        total_known_physical_output=sum((r['physical_RPC']or{}).get('known_output_tokens',0)for r in rows),
        all_cleaned=all(r['cleanup_complete']for r in rows),all_output_charge_verified=all(r['physical_output_matches_charge']for r in rows),
        Fable_calls=0,novelty_generalization_and_statistical_gain_not_assumed=True)
    if all('baseline'in group for group in groups.values()):
        package=[]
        for (task,seed),group in groups.items():
            a=group['feedback']['official_reward'];b=group['baseline']['official_reward']
            package.append(dict(task=task,seed=seed,feedback=a,baseline=b,delta=a-b if a is not None and b is not None else None))
        result.update(baseline_success=sum(r['baseline']==1 for r in package),package_vs_baseline=package)
    if args.round==45:
        result['conclusion']='No verified mechanism-induced full-task win. Sole feedback-only pass had no witness. Real witness exposed at6598output tokens, next response consumed1594remaining without executing repair. Preserve all12results; raw1vs0 is not mechanism support.'
    (ROOT/f'artifacts/public_oracle_final_analysis_{suffix}.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items()if k not in ['rows','paired']}))


if __name__=='__main__':main()
