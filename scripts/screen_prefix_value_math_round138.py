"""Screen observed decision laws; no scores/labels are used to pick a run."""
from collections import defaultdict
from datetime import datetime,timezone
import json
import math
from pathlib import Path
import statistics
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from power_agent.full_support_value_math_round138 import conditional_update,maximum_full_tv

def main():
    study=json.loads((ROOT/'artifacts/prefix_value_study_round128_20261016.json').read_text())
    rows=[r for r in study['records'] if '127.0.0.1' in r['endpoint'] and r['arm']=='process_value' and r['official_valid']]
    sites=[]
    for row in rows:
        path=Path(row['outcome']).parent/'agent/online_value_steps.jsonl'
        for line in path.read_text().splitlines():
            step=json.loads(line)
            probabilities=[math.exp(p) for p in step['base_log_probabilities']]
            kinds={kind:conditional_update(probabilities,step['process_values'],4.,kind) for kind in ['exponential','success_moment']}
            sites.append(dict(task=row['task'],generation=step['generation'],offset=step['offset'],updates=kinds,
                maximum_gain_before_critic=maximum_full_tv(probabilities)))
    summaries={}
    for kind in ['exponential','success_moment']:
        updates=[s['updates'][kind] for s in sites]
        thresholds=[u['critical_relative_error'] for u in updates if u['critical_relative_error'] is not None]
        error_grid=[]
        for epsilon in [0.,.005,.01,.02,.05,.1]:
            positive=[u for u in updates if u['estimated_full_gain']-2*epsilon*u['full_TV']>1e-12]
            error_grid.append(dict(ASSUMED_relative_error=epsilon,positive_conditional_bound_sites=len(positive),
                scope='Hypothetical Q-error bound, zero opportunity cost. Not an empirical or certified error estimate.'))
        summaries[kind]=dict(sites=len(updates),mean_outside_top8_mass=statistics.mean(1-u['support_mass'] for u in updates),
            mean_estimated_full_gain=statistics.mean(u['estimated_full_gain'] for u in updates),mean_full_TV=statistics.mean(u['full_TV'] for u in updates),
            median_critical_relative_error=statistics.median(thresholds),
            old_truncated_conservative_bound_positive_sites=sum(u['estimated_conditional_gain']-(1-u['support_mass'])>1e-12 for u in updates),
            hypothetical_error_screen=error_grid)
    counter=conditional_update([.45,.45],[.1,.2],4.)
    truncated=sum(p*v for p,v in zip(counter['guided_conditional'],[.1,.2]))
    cheap_screen=[]
    for threshold in [1e-5,1e-4,.001,.01]:
        skipped=[s for s in sites if s['maximum_gain_before_critic']<=threshold]
        cheap_screen.append(dict(local_gain_upper_bound_threshold=threshold,skippable_critic_calls=len(skipped),total_calls=len(sites),
            scope='For each skipped state, no value assignment in[0,1] can increase a bounded continuation reward by more than this threshold under this bounded-ratio update. Not a task-level loss/cost certificate.'))
    result=dict(at=datetime.now(timezone.utc).isoformat(),source_at=study['at'],local_scored_method_trials=len(rows),summaries=summaries,cheap_screen=cheap_screen,
        oracle_counterexample=dict(native_probabilities=[.45,.45,.1],true_success_Q=[.1,.2,1.],native_success=.235,
            old_top2_truncated_success=truncated,new_mass_preserved_success=.9*truncated+.1),
        true_Q_uniform_or_relative_error_verified=False,critic_resource_opportunity_cost_verified=False,
        deployed_to_original267=False,model_calls=0,
        conclusion='Mass-preserving update passes structural screening; actual gain remains unproven until within-state Q error and paid resource loss are resolved.',sites=sites)
    path=ROOT/'artifacts/prefix_value_mathematical_screen_round138_20261016.json'
    path.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='sites'},indent=2))

if __name__=='__main__':main()
