"""Export a scientific comparison of outcome AUC and within-task gains."""
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path('/cpfs01/pnx/power_agent')
sys.path.insert(0,str(ROOT))
from scripts.summarize_historical_validation_round112 import paired_summary


def main():
    out=ROOT/'artifacts/trajectory_selection_evidence_round117_20261015'
    out.mkdir(exist_ok=True)
    transfer=json.loads((ROOT/'artifacts/cross_model_terminal_value_round110_20261015/results.json').read_text())
    context=json.loads((ROOT/'artifacts/full_context_selection_round113_20261015/analysis.json').read_text())
    margin=json.loads((ROOT/'artifacts/frozen_pool_sampling_round114_20261015/results.json').read_text())
    learned=transfer['instruction_and_execution']['r90']['pair_selections']
    learned_summary=paired_summary([r['reward'] for r in learned],[r['base_reward'] for r in learned])
    items=[('Learned execution score',learned_summary),
           ('Qwen full public trace',context['cohorts']['r90']),
           ('Crossfit margin (exploratory)',margin['task_crossfit_margin']['r90'])]
    aucs=[transfer['instruction_only']['all']['AUC'],transfer['instruction_and_execution']['all']['AUC'],context['AUC']]
    with plt.rc_context({'font.size':10,'axes.spines.top':False,'axes.spines.right':False}):
        fig,axes=plt.subplots(1,2,figsize=(12,4.7),gridspec_kw={'width_ratios':[1,1.45]})
        colors=['#a1a7ad','#4287b0','#335f86']
        bars=axes[0].bar(np.arange(3),aucs,color=colors,width=.62)
        axes[0].set_xticks(np.arange(3),['Task text\nonly','Learned task\n+ execution','Qwen full\npublic trace'])
        axes[0].set_ylim(0,1.04);axes[0].axhline(.5,color='gray',linestyle=':',linewidth=1)
        axes[0].set_ylabel('Across-trajectory AUROC')
        axes[0].set_title('359 scored trajectories')
        axes[0].bar_label(bars,labels=[f'{v:.3f}' for v in aucs],padding=4)
        values=[r['paired_gain_count'] for _,r in items]
        intervals=np.array([r['task_bootstrap_gain_95_interval'] for _,r in items])*85
        error=np.stack([np.array(values)-intervals[:,0],intervals[:,1]-np.array(values)])
        axes[1].barh(np.arange(3),values,color=['#4287b0','#335f86','#48876d'],height=.52)
        axes[1].errorbar(values,np.arange(3),xerr=error,fmt='none',ecolor='#333333',capsize=4,linewidth=1.2)
        axes[1].axvline(0,color='#555555',linewidth=1)
        axes[1].axvline(6,color='#9d673b',linestyle='--',linewidth=1)
        axes[1].set_yticks(np.arange(3),[name for name,_ in items]);axes[1].invert_yaxis()
        axes[1].set_xlim(-10,7);axes[1].set_xlabel('Gain in successful tasks relative to base (25 / 85)')
        axes[1].set_title('85 paired tasks: selection gain and uncertainty')
        axes[1].text(5.85,.03,'Oracle headroom: +6',transform=axes[1].get_xaxis_transform(),
                     rotation=90,ha='right',va='bottom',fontsize=8,color='#80532e')
        fig.suptitle('Trajectory outcome scoring and within-task selection',fontsize=14)
        fig.text(.02,.015,'Bars on left use all 359 trajectories; right uses the first 85 paired tasks. '
                 'Intervals: exploratory task bootstrap (95%).\nMargin fitting holds out whole tasks; analysis remains retrospective. '
                 'Oracle headroom is not an achieved method result.',fontsize=8,color='#444444')
        fig.tight_layout(rect=(0,.10,1,.93))
        fig.savefig(out/'selection_evidence.png',dpi=180,bbox_inches='tight')
        fig.savefig(out/'selection_evidence.pdf',bbox_inches='tight')
        plt.close(fig)
    (out/'data.json').write_text(json.dumps(dict(AUC=aucs,paired_results=dict(items),oracle_headroom=6),indent=2)+'\n')
    print(str(out/'selection_evidence.png'))


if __name__=='__main__':main()
