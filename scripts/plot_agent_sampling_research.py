"""Export scientific plots from saved exact/Monte Carlo checks."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
r=json.loads((ROOT/'artifacts/agent_sampling_theory_checks_20261011.json').read_text())
likelihood=json.loads((ROOT/'artifacts/public_tmax_sampling_20261011/native_paired_likelihood_summary.json').read_text())
fig,axes=plt.subplots(1,3,figsize=(14,4.2),constrained_layout=True)
alpha=np.linspace(1,2.5,100);p=np.array([.06]*10+[.4]);success=[]
for a in alpha:
 w=p**a;success.append(w[:10].sum()/w.sum())
axes[0].plot(alpha,success);axes[0].set(xlabel='Power exponent',ylabel='Success probability',
 title='Correct traces split into ten modes',ylim=(0,1));axes[0].axhline(.6,color='gray',ls=':')
rare=r['rare_event']
for name,label in [('unguided','Unguided SMC'),('poor_twist_corrected','Poor twist, corrected'),('ideal_doob','Oracle Doob proposal')]:
 rows=[x for x in rare['smc'] if x['method']==name]
 axes[1].errorbar([x['particles'] for x in rows],[x['mean_reward'] for x in rows],
  yerr=[1.96*x['reward_se'] for x in rows],marker='o',label=label,capsize=3)
axes[1].axhline(rare['reward_tilt_success'],color='black',ls=':',label='Exact tilted law')
axes[1].set(xscale='log',xlabel='Particles',ylabel='Mean success',title='Rare-event toy, 500 repetitions')
axes[1].legend(fontsize=7)
groups=likelihood['groups'];est=[g['within_task_success_higher_fraction'] for g in groups]
lo=[v-g['paired_win_bootstrap_95_interval'][0] for v,g in zip(est,groups)]
hi=[g['paired_win_bootstrap_95_interval'][1]-v for v,g in zip(est,groups)]
axes[2].errorbar(range(len(groups)),est,yerr=[lo,hi],fmt='o',capsize=5)
axes[2].axhline(.5,color='gray',ls=':');axes[2].set_xticks(range(len(groups)),[g['model'] for g in groups])
axes[2].set(ylabel='Success has higher first-turn likelihood',ylim=(0,1),title='20 paired public tasks per model')
for a in axes:a.grid(alpha=.2)
fig.savefig(ROOT/'artifacts/agent_sampling_research_20261011.png',dpi=180)
fig.savefig(ROOT/'artifacts/agent_sampling_research_20261011.pdf')
print('Saved PNG and PDF scientific figure.')
