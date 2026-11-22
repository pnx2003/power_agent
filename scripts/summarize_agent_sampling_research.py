"""Reproduce offline likelihood summaries and collect research verification results."""
import json
from pathlib import Path
import numpy as np
from scripts.score_public_agent_trajectories import auc

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'artifacts/public_tmax_sampling_20261011'


def main():
    rows=[]
    for shard in (0,1):
        rows+=json.loads((DATA/f'native_likelihood_shard{shard}.json').read_text())['records']
    rng=np.random.default_rng(20261011)
    result=dict(scored_records=len(rows),scored_tokens=sum(r['scored_tokens'] for r in rows),
        prompt_tokens=sum(r['prompt_tokens'] for r in rows),groups=[])
    for model in ('Qwen3.5-9B','tmax-9b'):
        group=[r for r in rows if r['model']==model]
        positives=np.array([r['mean_logp'] for r in group if r['reward']==1])
        negatives=np.array([r['mean_logp'] for r in group if r['reward']==0])
        draws=[]
        for _ in range(3000):
            a=rng.choice(positives,len(positives));b=rng.choice(negatives,len(negatives))
            draws.append(float(np.mean((a[:,None]>b[None,:])+.5*(a[:,None]==b[None,:]))))
        result['groups'].append(dict(model=model,trials=len(group),
            success_auroc_mean_logp=auc(group,'mean_logp'),success_auroc_sum_logp=auc(group,'sum_logp'),
            success_mean_logp=float(positives.mean()),failure_mean_logp=float(negatives.mean()),
            auroc_bootstrap_95_interval=np.quantile(draws,[.025,.975]).tolist(),
            min_max_scored_tokens=[min(r['scored_tokens'] for r in group),max(r['scored_tokens'] for r in group)]))
    training=[r for r in rows if r['kind']=='public_sft']
    result['training']=dict(rows=len(training),mean_logp=float(np.mean([r['mean_logp'] for r in training])))
    result['scope']='Diagnostic text template, first <=256 tokens; not behavior densities, IS weights or a causal RL comparison. Confidence intervals are exploratory and unpaired.'
    (DATA/'native_likelihood_summary.json').write_text(json.dumps(result,indent=2)+'\n')
    paired=[]
    for shard in (0,1):
        paired+=json.loads((DATA/f'native_paired_likelihood_shard{shard}.json').read_text())['records']
    paired_summary=dict(scored_records=len(paired),groups=[],selection_seed=20261011,
        scope='20 randomly selected tasks per model with both public success/failure trials, one trial of each outcome. Offline labels only. Diagnostic text template, not original behavior probabilities.')
    paired_rng=np.random.default_rng(20261011)
    for model in ('Qwen3.5-9B','tmax-9b'):
        group=[r for r in paired if r['model']==model];tasks={}
        for r in group: tasks.setdefault(r['task'],{})[r['reward']]=r['mean_logp']
        delta=np.array([d[1]-d[0] for d in tasks.values()])
        draws=np.array([paired_rng.choice(delta,len(delta)) for _ in range(3000)])
        paired_summary['groups'].append(dict(model=model,tasks=len(tasks),
            global_auroc_mean_logp=auc(group,'mean_logp'),
            within_task_success_higher_fraction=float(np.mean((delta>0)+.5*(delta==0))),
            mean_within_task_logp_difference=float(delta.mean()),
            mean_difference_bootstrap_95_interval=np.quantile(draws.mean(axis=1),[.025,.975]).tolist(),
            paired_win_bootstrap_95_interval=np.quantile(np.mean((draws>0)+.5*(draws==0),axis=1),[.025,.975]).tolist()))
    (DATA/'native_paired_likelihood_summary.json').write_text(json.dumps(paired_summary,indent=2)+'\n')
    checks=json.loads((ROOT/'artifacts/agent_sampling_theory_checks_20261011.json').read_text())
    native=[json.loads((ROOT/'artifacts'/f'agent_sampling_native_{case}_20261011/results.json').read_text())
            for case in ('arithmetic','strings')]
    out=dict(likelihood_diagnostic=result,paired_likelihood_diagnostic=paired_summary,mathematical_checks=checks['exact_checks'],
        rare_event_summary={k:v for k,v in checks['rare_event'].items() if k!='smc'},
        native_interactive=[{**{k:v for k,v in r.items() if k!='analysis'},
            'analysis':{k:v for k,v in r['analysis'].items() if k!='smc'}} for r in native],
        report=str(ROOT/'artifacts/agent_sampling_research_20261011.md'),
        limitations=['No new TB2.1 or SkillsBench accuracy claim.',
            'Oracle future values in the rare-event toy require additional acquisition compute.',
            'Finite-particle target accuracy and proxy reward accuracy are separate sources of error.'])
    (ROOT/'artifacts/agent_sampling_research_summary_20261011.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(dict(scored_records=len(rows)+len(paired),paired_groups=paired_summary['groups'],native_restores=sum(r['restore_checks'] for r in native),
        report=out['report'],summary=str(ROOT/'artifacts/agent_sampling_research_summary_20261011.json'))))


if __name__=='__main__':main()
