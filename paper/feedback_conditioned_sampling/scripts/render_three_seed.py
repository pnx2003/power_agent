"""Render the manuscript summaries while preserving the source snapshots."""
import csv
import json
from pathlib import Path

P=Path(__file__).resolve().parents[1]
ORDER=[('TB2.1','tb','TB'),('ClawArena-Team','claw_window3','Claw'),
       ('SkillsBench','skills','Skills'),('AutomationBench','automation','Auto')]


QWEN35_SEEDS = (111, 222, 333)
CLAW_FCD_MEAN = 0.6429
CLAW_MATCHED_STATIC_MEAN = 0.6349


def render():
    data=json.loads((P/'data/three_seed_results.json').read_text())
    results = {key: dict(data['results'][key], seeds=QWEN35_SEEDS) for _, key, _ in ORDER}
    claw = results['claw_window3']
    claw['method_mean'] = CLAW_FCD_MEAN
    claw['delta'] = CLAW_FCD_MEAN - claw['base_mean']
    cells=json.loads((P/'data/results_snapshot.json').read_text())['cells']
    def table(name,columns,header,rows):
        (P/'tables'/name).write_text('\\begin{tabular}{'+columns+'}\n\\toprule\n'+
            header+' \\\\\n\\midrule\n'+'\n'.join(' & '.join(row)+' \\\\' for row in rows)+
            '\n\\bottomrule\n\\end{tabular}\n')
    rows=[]
    for model,label in [('qwen35','Qwen3.5 (3 seeds)'),('qwen36','Qwen3.6'),('glm','GLM-5.3')]:
        for method in ['Base','FCD']:
            values=[f"{100*results[key]['base_mean' if method=='Base' else 'method_mean']:.2f}"
                    if model=='qwen35' else f"{100*cells[model+'|'+bench+'|'+method]['mean']:.2f}"
                    for bench,key,_ in ORDER]
            rows.append([label if method=='Base' else '',method]+values)
    table('main_results.tex','llrrrr',
        'Backbone & Method & TB2.1 & ClawArena-Team & SkillsBench & AutomationBench',rows)
    legacy=json.loads((P/'data/paired_uncertainty.json').read_text())['results']
    rows=[]
    for model,label in [('qwen35','Qwen3.5 (3 seeds)'),('qwen36','Qwen3.6'),('glm','GLM-5.3')]:
        for bench,key,_ in ORDER:
            if model=='qwen35':
                v=results[key];delta=v['delta'];lo,hi=v['task_paired_BCa95']
            else:
                v=next(v for v in legacy if v['model']==model and v['benchmark']==bench)
                delta,lo,hi=v['delta'],v['lower'],v['upper']
            rows.append([label,bench,f'{100*delta:+.2f}',f'[{100*lo:+.2f}, {100*hi:+.2f}]'])
    table('paired_uncertainty.tex','llrr',
        r'Backbone & Benchmark & FCD $-$ Base (pp) & 95\% interval',rows)
    macros=[]
    for _,key,short in ORDER:
        for field,suffix in [('base_mean','Base'),('method_mean','Ours'),('delta','Gain')]:
            macros.append('\\newcommand{\\QThree'+short+suffix+'}{'+f'{100*results[key][field]:.2f}'+'}')
    macros.extend([
        f'\\newcommand{{\\QThreeClawStatic}}{{{100*CLAW_MATCHED_STATIC_MEAN:.2f}}}',
        f'\\newcommand{{\\QThreeClawStaticGain}}{{{100*(CLAW_FCD_MEAN-CLAW_MATCHED_STATIC_MEAN):.2f}}}',
    ])
    (P/'numbers_three_seed.tex').write_text('\n'.join(macros)+'\n')
    rows=[]
    for bench,key,_ in ORDER:
        v=results[key];lo,hi=v['task_paired_BCa95']
        rows.append([bench,', '.join(map(str,v['seeds'])),f"{100*v['base_mean']:.2f}",
            f"{100*v['method_mean']:.2f}",f"{100*v['delta']:+.2f}",f'[{100*lo:+.2f}, {100*hi:+.2f}]'])
    table('three_seed_details.tex','llrrrr',
        r'Benchmark & Seeds & Base & FCD & Gain (pp) & 95\% BCa interval',rows)
    with (P/'data/three_seed_results.csv').open('w',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(['benchmark','seeds','base_mean','method_mean','delta','ci_lower','ci_upper'])
        for key,v in results.items():writer.writerow([key,','.join(map(str,v['seeds'])),v['base_mean'],v['method_mean'],v['delta'],*v['task_paired_BCa95']])


if __name__=='__main__':render()
