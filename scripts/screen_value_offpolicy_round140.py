"""Read-only diagnostic from all scored zero-strength trajectories; no new calls."""
from datetime import datetime,timezone
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from power_agent.off_policy_value_screen_round140 import evaluate_trace
ART=ROOT/'artifacts'

def analyze(study):
    cohorts={}
    for scope in ['all_completed_zero','local_completed_zero','registered_development3']:
        rows=[r for r in study['records'] if r['arm']=='process_zero' and r['official_valid']]
        if scope=='local_completed_zero':rows=[r for r in rows if '127.0.0.1' in r['endpoint']]
        if scope=='registered_development3':rows=[r for r in rows if r['cohort']=='development3']
        data=[]
        for row in rows:
            f=Path(row['outcome']).parent/'agent/online_value_steps.jsonl'
            steps=[json.loads(l) for l in f.read_text().splitlines()] if f.exists() else []
            assert all(s['beta']==0. for s in steps)
            data.append(dict(task=row['task'],reward=row['reward'],outcome=row['outcome'],decisions=[
                dict(probabilities=s['base_probabilities_on_support'],values=s['process_values'],selected_index=s['selected_index']) for s in steps]))
        n=len(data);rng=np.random.default_rng(2026101600)
        draws=rng.integers(n,size=(4000,n)) if n else None
        def summary(values):
            v=np.array(values);means=v[draws].mean(axis=1)
            return dict(mean=float(v.mean()),task_bootstrap_95_interval=np.quantile(means,[.025,.975]).tolist())
        kinds={}
        for kind in ['exponential','success_moment']:
            curves=[];records=[]
            for alpha in [0.,.01,.05,.1,.25,.5,1.]:
                estimates=[evaluate_trace(d['decisions'],d['reward'],kind=kind,alpha=alpha) for d in data]
                weights=np.array([e['weight'] for e in estimates])
                curves.append(dict(alpha=alpha,ordinary_IS=summary([e['ordinary_IS_difference'] for e in estimates]),DR=summary([e['DR_difference'] for e in estimates]),
                    mean_weight=float(weights.mean()),effective_sample_size=float(weights.sum()**2/(weights@weights))))
                if alpha==1.:
                    records=[dict(task=d['task'],reward=d['reward'],**e) for d,e in zip(data,estimates)]
            kinds[kind]=dict(gradients={key:summary([r[key] for r in records]) for key in ['gradient_raw','gradient_state_baseline','gradient_DR']},curves=curves,records=records)
        cohorts[scope]=dict(tasks=n,successes=sum(d['reward']==1 for d in data),kinds=kinds)
    result=dict(at=datetime.now(timezone.utc).isoformat(),source_at=study['at'],cohorts=cohorts,model_calls=0,
        policy_family='At original sparse decision sites, mixture (1-alpha)*p_zero+alpha*q_value, with fixed strength4; both existing exponential and pre-existing success-moment policies reported. No estimator/alpha selected to manufacture positive results.',
        scope='Only the clipped zero-policy continuation/resource contract, not native generation or the new full-support pilot. All logged decisions retained, including unpublished interrupted responses.',
        proof_assumptions=['Logged propensities are the actual sampling probabilities; no future reward enters policy scores.',
            'Common environment/computation transition law; guide incurs the same query contract as zero. Complete inclusion of a fixed cohort required for an unbiased design-based claim.'],
        limitations=['Main study incomplete. Completed-only cohort selection can depend on outcomes/duration; no unbiased or confidence-certified full89 claim.',
            'One trajectory per task at a common fixed seed; task bootstrap is exploratory, not a uniform Q-error or policy improvement certificate.',
            'Trajectory importance sampling is not best-of-N: it estimates a distributional expectation offline and never selects a completed answer.',
            'No cost-free or native-baseline superiority follows from these identities.'],
        primary_source='https://proceedings.mlr.press/v48/jiang16.html')
    path=ART/'prefix_value_offpolicy_screen_round140_20261016.json';tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(result,indent=2)+'\n');tmp.replace(path)
    print(json.dumps({scope:dict(tasks=cohort['tasks'],gradients={k:v['gradients'] for k,v in cohort['kinds'].items()}) for scope,cohort in cohorts.items()},indent=2))
    return result

if __name__=='__main__':analyze(json.loads((ART/'prefix_value_study_round128_20261016.json').read_text()))
