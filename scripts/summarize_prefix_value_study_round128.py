"""Joint89-task process-decoding evidence, with three-task development results separated."""
from collections import Counter
from datetime import datetime,timezone
import json
import math
import random
from pathlib import Path
import sys

ROOT=Path('/cpfs01/pnx/power_agent')
sys.path[:0]=[str(ROOT),'/cpfs01/pnx/terminal-bench-2-1']
from scripts.tb21_full80k_round84 import official_score_valid
ART=ROOT/'artifacts'
MANIFESTS=[ART/'tb21_manifest_qwen35_prefix_value_round127_20261016.json',ART/'tb21_manifest_qwen35_prefix_value_full_round128_20261016.json',ART/'tb21_manifest_qwen35_prefix_native_baseline_round129_20261016.json']


def choice(probabilities,u):
    cumulative=0.
    for i,p in enumerate(probabilities):
        cumulative+=p
        if u<cumulative:return i
    return len(probabilities)-1


def main():
    from power_agent.prefix_value_decoding_round127 import tilted_probabilities,success_probability
    manifests=[json.loads(p.read_text()) for p in MANIFESTS]
    records=[]
    dev=set(manifests[0]['tasks'])
    for origin,m in zip(['pilot','extension','native_baseline'],manifests):
        for row in m['rows']:
            cohort='development3' if row['task'] in dev else 'extension86'
            arm='native_base' if origin=='native_baseline' else row['arm']
            path=Path(row['outcome']);outcome=json.loads(path.read_text()) if path.exists() else {}
            phase=outcome.get('phase','pending');step_file=path.parent/'agent/online_value_steps.jsonl'
            steps=[json.loads(l) for l in step_file.read_text().splitlines()] if step_file.exists() else []
            consistent=True
            for s in steps:
                expected=tilted_probabilities(s['base_log_probabilities'],s['process_values'],s['beta'])
                consistent &= all(math.isclose(a,b,abs_tol=1e-12) for a,b in zip(expected,s['guided_probabilities']))
                consistent &= choice(expected,s['uniform'])==s['selected_index']
                labels=s['critic_label_logprobs']
                consistent &= all(math.isclose(v,success_probability(labels[2*i],labels[2*i+1]),abs_tol=1e-12) for i,v in enumerate(s['process_values']))
            records.append(dict(task=row['task'],arm=arm,cohort=cohort,origin=origin,endpoint=row['endpoint'],outcome=str(path),phase=phase,
                reward=outcome.get('raw_reward'),official_valid=official_score_valid(outcome),
                cleanup=outcome.get('cleanup_complete',False),resources=outcome.get('actual_resources_verified',False),billing=outcome.get('output_charge_verified',False),
                physical_RPC=outcome.get('physical_RPC'),steps=len(steps),weights_and_choices_consistent=bool(consistent),
                changed_token_choices=sum(choice(s['base_probabilities_on_support'],s['uniform'])!=s['selected_index'] for s in steps),
                mean_TV=sum(s['distribution_TV'] for s in steps)/len(steps) if steps else 0.,
                mean_value_range=sum(max(s['process_values'])-min(s['process_values']) for s in steps)/len(steps) if steps else 0.,
                mean_top8_mass=sum(s['top_k_base_mass'] for s in steps)/len(steps) if steps else None,
                first_selected_value=steps[0]['process_values'][steps[0]['selected_index']] if steps else None,
                last_selected_value=steps[-1]['process_values'][steps[-1]['selected_index']] if steps else None))
    summaries={}
    scopes={'all89':records,
        'development3':[r for r in records if r['cohort']=='development3'],
        'extension86':[r for r in records if r['cohort']=='extension86'],
        'local':[r for r in records if '127.0.0.1' in r['endpoint']],
        'remote147':[r for r in records if '109.22.128.147' in r['endpoint']]}
    for cohort,subset in scopes.items():
        arms={a:dict(scored=sum(r['official_valid'] for r in subset if r['arm']==a),successes=sum(r['official_valid'] and r['reward']==1 for r in subset if r['arm']==a)) for a in ['process_zero','process_value','native_base']}
        pairs=[]
        for task in sorted({r['task'] for r in subset}):
            by={r['arm']:r for r in subset if r['task']==task and r['official_valid']}
            if 'process_value' in by and 'process_zero' in by:pairs.append((by['process_value']['reward'],by['process_zero']['reward']))
        wins=sum(a>b for a,b in pairs);losses=sum(a<b for a,b in pairs);n=wins+losses
        p=min(1.,2*sum(math.comb(n,i) for i in range(min(wins,losses)+1))/2**n) if n else 1.
        comparisons={}
        for left,right in [('process_value','process_zero'),('process_value','native_base'),('process_zero','native_base')]:
            matches=[]
            for task in sorted({r['task'] for r in subset}):
                by={r['arm']:r for r in subset if r['task']==task and r['official_valid']}
                if left in by and right in by:
                    assert by[left]['endpoint']==by[right]['endpoint']
                    matches.append((by[left]['reward'],by[right]['reward']))
            w=sum(a>b for a,b in matches);l=sum(a<b for a,b in matches);k=w+l
            exact=min(1.,2*sum(math.comb(k,i) for i in range(min(w,l)+1))/2**k) if k else 1.
            interval=None
            if len(matches)>=2 and k:
                rng=random.Random(2026101600)
                differences=[a-b for a,b in matches]
                draws=sorted(sum(differences[rng.randrange(len(differences))] for _ in differences)/len(differences) for _ in range(2000))
                interval=[draws[49],draws[1949]]
            comparisons[left+'_vs_'+right]=dict(pairs=len(matches),left_successes=sum(a==1 for a,b in matches),right_successes=sum(b==1 for a,b in matches),wins=w,losses=l,exact_McNemar_two_sided_p=exact,
                paired_gain_fraction=(w-l)/len(matches) if matches else None,task_bootstrap_gain_95_interval=interval,
                interval_scope='Exploratory paired task bootstrap,2000 resamples; absent for no discordance. Not an equivalence claim or a multiple-comparison correction.')
        summaries[cohort]=dict(arms=arms,paired_tasks=len(pairs),wins=wins,losses=losses,exact_McNemar_two_sided_p=p,comparisons=comparisons)
    value_association={}
    controls=[r for r in records if r['arm']=='process_zero' and r['official_valid'] and r['first_selected_value'] is not None]
    for field in ['first_selected_value','last_selected_value']:
        positives=[r[field] for r in controls if r['reward']==1]
        negatives=[r[field] for r in controls if r['reward']==0]
        auc=sum((a>b)+.5*(a==b) for a in positives for b in negatives)/(len(positives)*len(negatives)) if positives and negatives else None
        value_association[field]=dict(tasks=len(controls),successes=len(positives),AUC=auc,
            Brier=sum((r[field]-r['reward'])**2 for r in controls)/len(controls) if controls else None,
            scope='One selected-prefix value per control task; outcome association only, not within-state action ranking or an independent calibration set.')
    ledger=[r['physical_RPC'] for r in records if r['physical_RPC']]
    accounted={r['outcome'] for r in records if r['physical_RPC']}
    infrastructure_attempts=[]
    for manifest in manifests:
        for attempt in manifest.get('infrastructure_attempts',[]):
            if attempt['outcome'] not in accounted:
                infrastructure_attempts.append(attempt)
                ledger.append(attempt.get('physical_RPC') or {})
                accounted.add(attempt['outcome'])
    unknown_usage=sum(d.get('requests',0)-d.get('valid_output_responses',0) for d in ledger)
    result=dict(at=datetime.now(timezone.utc).isoformat(),planned_trials=len(records),terminal_trials=sum(r['phase']=='terminal' for r in records),
        valid_scored_trials=sum(r['official_valid'] for r in records),
        invalid_terminal_trials=sum(r['phase']=='terminal' and not r['official_valid'] for r in records),
        complete=len(records)==267 and all(r['official_valid'] and r['cleanup'] and r['resources'] and r['weights_and_choices_consistent'] for r in records),
        phase_counts=dict(Counter(r['phase'] for r in records)),control_value_outcome_association=value_association,summaries=summaries,records=records,
        outcomes_complete=len(records)==267 and all(r['official_valid'] and r['cleanup'] and r['resources'] for r in records),
        complete_cost_accounting=all(r['billing'] for r in records) and unknown_usage==0,
        infrastructure_attempts=infrastructure_attempts,
        costs=dict(known_input_tokens=sum(d.get('known_input_tokens',0) for d in ledger),known_output_tokens=sum(d.get('known_output_tokens',0) for d in ledger),
                   unknown_final_usage_requests=sum(d.get('requests',0)-d.get('valid_output_responses',0) for d in ledger),
                   scope='Terminal current-task ledgers plus retained infrastructure attempts; excludes live requests and separately recorded interface/fidelity/feature diagnostics. Cached input is included; not GPU seconds.'),
        limitations=manifests[1]['limitations'])
    resource_path=ART/'inference_resource_policy_amendment_round155_20261016.json'
    if resource_path.exists():
        resource=json.loads(resource_path.read_text())
        result['resource_policy_amendment']=dict(source=str(resource_path),
            first_transient_pause_at=resource['first_transient_pause_at'],
            cooperative_regime_started_at=resource['cooperative_regime_started_at'])
        result['limitations']=list(result['limitations'])+[
            'GPU keepalive contention changed during local trials on2026-10-16: brief pause12:27UTC, cooperative yielding from12:30UTC. Scores/costs retained; mixed-regime pairs are not clean causal sampler comparisons. See resource_policy_amendment.']
    (ART/'prefix_value_study_round128_20261016.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ['at','planned_trials','terminal_trials','complete','phase_counts','summaries','costs']},indent=2))


if __name__=='__main__':main()
