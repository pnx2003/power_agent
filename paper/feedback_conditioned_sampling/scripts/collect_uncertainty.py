"""Paired task bootstrap; Claw rounds are clustered by their full scenario."""
import json
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parents[1];rows=[json.loads(l) for l in (P/'data/task_results.jsonl').open()];snapshot=json.loads((P/'data/results_snapshot.json').read_text());rng=np.random.default_rng(111);reports=[];lines=[]
for model,label in [('qwen35','Qwen3.5'),('qwen36','Qwen3.6'),('glm','GLM-5.3')]:
 for bench in ['TB2.1','ClawArena-Team','SkillsBench','AutomationBench']:
  base={x['task']:x for x in rows if (x['model'],x['benchmark'],x['method'])==(model,bench,'Base')};main={x['task']:x for x in rows if (x['model'],x['benchmark'],x['method'])==(model,bench,'FCD')}
  if not base or set(base)!=set(main):continue
  names=sorted(base);n=len(names);indices=rng.integers(0,n,size=(5000,n))
  if bench=='ClawArena-Team':
   delta=np.array([main[t]['passed']-base[t]['passed'] for t in names]);denom=np.array([base[t]['total'] for t in names]);samples=delta[indices].sum(axis=1)/denom[indices].sum(axis=1);estimate=delta.sum()/denom.sum();unit='scenario-clustered round success'
  else:
   delta=np.array([main[t]['score']-base[t]['score'] for t in names]);samples=delta[indices].mean(axis=1);estimate=delta.mean();unit='task mean reward' if bench in ['SkillsBench','AutomationBench'] else 'task success'
  lo,hi=np.quantile(samples,[.025,.975]);reports.append(dict(model=model,benchmark=bench,n=n,delta=estimate,lower=float(lo),upper=float(hi),replicates=5000,seed=111,unit=unit));lines.append(f'{label} & {bench} & {estimate*100:+.2f} & [{lo*100:+.2f}, {hi*100:+.2f}] \\\\')
(P/'data/paired_uncertainty.json').write_text(json.dumps(dict(method='Paired nonparametric percentile bootstrap on fixed selected trajectories; task resampling, scenario clustering forClaw micro-averaged round success. These intervals quantify variation over benchmark tasks, not independent sampling-seed variation.',results=reports),indent=2))
(P/'tables/paired_uncertainty.tex').write_text('\\begin{tabular}{llrr}\n\\toprule\nBackbone & Benchmark & FCD $-$ Base (pp) & 95\\% interval \\\\\n\\midrule\n'+'\n'.join(lines)+'\n\\bottomrule\n\\end{tabular}\n')
print('Paired intervals',len(reports))
if (P/'data/three_seed_results.json').exists():
 from render_three_seed import render
 render()
