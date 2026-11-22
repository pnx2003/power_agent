"""Fit within-state action contrasts, instead of between-task success difficulty."""
from datetime import datetime,timezone
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from power_agent.off_policy_value_screen_round140 import evaluate_trace

ART=ROOT/'artifacts';DEST=ART/'action_contrast_value_round142_20261016'

def main():
    DEST.mkdir(exist_ok=True)
    study=json.loads((ART/'prefix_value_study_round128_20261016.json').read_text())
    rows=[r for r in study['records'] if r['arm']=='process_zero' and r['official_valid']]
    folds={task:i%5 for i,task in enumerate(sorted({r['task'] for r in study['records']}))}
    data=[]
    for row in rows:
        f=Path(row['outcome']).parent/'agent/online_value_steps.jsonl';steps=[]
        for line in f.read_text().splitlines():
            s=json.loads(line);assert s['beta']==0.
            p=np.array(s['base_probabilities_on_support']);v=np.array(s['process_values'])
            features=np.stack([v,np.log(p)],axis=1);centered=features-p@features
            steps.append(dict(p=p,v=v,centered=centered,index=s['selected_index'],baseline=float(p@v)))
        data.append(dict(task=row['task'],fold=folds[row['task']],reward=row['reward'],steps=steps))
    def fit(training):
        states=[s for d in training for s in d['steps']]
        scale=np.sqrt(np.mean([s['p']@(s['centered']**2) for s in states],axis=0))
        x=np.array([s['centered'][s['index']]/scale for d in training for s in d['steps']])
        y=np.array([d['reward']-s['baseline'] for d in training for s in d['steps']])
        coef=np.linalg.solve(x.T@x+.1*len(training)*np.eye(2),x.T@y)
        return dict(features=['critic_value','log_probability_on_support'],scale=scale.tolist(),coef=coef.tolist(),ridge_per_trajectory=.1,
            target='Terminal return minus state-only mean critic, regressed on action features centered under exact logged conditional policy. No intercept.',
            training_tasks=sorted(d['task'] for d in training),score_clip=[-.5,.5],policy_strength=1.)
    models={}
    for fold in range(5):
        head=fit([d for d in data if d['fold']!=fold]);models[fold]=head
        (DEST/f'head_fold{fold}.json').write_text(json.dumps(head,indent=2)+'\n')
    full=fit(data);(DEST/'head_all_training_tasks.json').write_text(json.dumps(full,indent=2)+'\n')
    records=[]
    for d in data:
        head=models[d['fold']];assert d['task'] not in head['training_tasks'];decisions=[];brier_change=0.;raw_change=0.
        for s in d['steps']:
            score=np.clip((s['centered']/head['scale'])@head['coef'],-.5,.5)
            predicted=np.clip(s['baseline']+score,0.,1.);i=s['index']
            brier_change+=(s['baseline']-d['reward'])**2-(predicted[i]-d['reward'])**2
            raw_change+=(s['baseline']-d['reward'])**2-(s['v'][i]-d['reward'])**2
            decisions.append(dict(probabilities=s['p'].tolist(),values=score.tolist(),control_values=predicted.tolist(),selected_index=i))
        result=evaluate_trace(decisions,d['reward'],kind='exponential',strength=1.)
        records.append(dict(task=d['task'],reward=d['reward'],fold=d['fold'],conditional_Brier_improvement_sum=brier_change,
            original_critic_conditional_Brier_improvement_sum=raw_change,**result))
    rng=np.random.default_rng(2026101600);n=len(records);draws=rng.integers(n,size=(4000,n))
    summaries={}
    for key in ['ordinary_IS_difference','DR_difference','gradient_raw','gradient_state_baseline','gradient_DR','conditional_Brier_improvement_sum','original_critic_conditional_Brier_improvement_sum']:
        values=np.array([r[key] for r in records]);summaries[key]=dict(mean=float(values.mean()),task_bootstrap_95_interval=np.quantile(values[draws].mean(axis=1),[.025,.975]).tolist())
    w=np.array([r['weight'] for r in records])
    result=dict(at=datetime.now(timezone.utc).isoformat(),source_at=study['at'],trajectories=len(data),tasks=len(data),sites=sum(len(d['steps']) for d in data),summaries=summaries,
        effective_sample_size=float(w.sum()**2/(w@w)),mean_weight=float(w.mean()),records=records,
        design='One fixed2-feature ridge fit, original task folds, no intercept, exact per-state policy centering and p-weighted training-fold scales. Scores clipped[-.5,.5], fixed exponential strength1. Crossfit target excludes target-task outcomes.',
        online_deployed=False,model_calls=0,
        limitations=['Exploratory analysis after prior raw-gradient inspection, not preregistered confirmatory evidence.',
            'Completed-only old clipped-zero cohort, not native/full-support policy; duration selection and common fixed seed prevent a confidence-certified full89 claim.',
            'No independent future rollout selected or generated. Crossfit importance/DR estimates are not actual new task results.',
            'Brier differences summed across visited states and clustered by entire trajectory; no trajectory-length normalization depending on future outcome.'])
    (DEST/'crossfit_analysis.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ['records','limitations']},indent=2))

if __name__=='__main__':main()
