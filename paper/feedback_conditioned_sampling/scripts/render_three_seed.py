"""Render the manuscript summaries while preserving the source snapshots."""
import csv
import json
from pathlib import Path

P=Path(__file__).resolve().parents[1]
ORDER=[('TB2.1','tb','TB'),('ClawArena-Team','claw_window3','Claw'),
       ('SkillsBench','skills','Skills'),('AutomationBench','automation','Auto')]


CLAW_CONFIRM_FCD_MEAN = 465 / 756
CLAW_CONFIRM_STATIC_MEAN = 457 / 756


def render():
    results = {}
    with (P/'data/three_seed_results.csv').open(newline='') as stream:
        for row in csv.DictReader(stream):
            seeds = tuple(int(s.strip()) for s in row['seeds'].split(',') if s.strip())
            results[row['benchmark']] = {
                'seeds': seeds,
                'base_mean': float(row['base_mean']),
                'method_mean': float(row['method_mean']),
                'delta': float(row['delta']),
                'ci95': (float(row['ci_lower']), float(row['ci_upper'])),
            }
    cells=json.loads((P/'data/results_snapshot.json').read_text())['cells']
    def table(name,columns,header,rows):
        (P/'tables'/name).write_text('\\begin{tabular}{'+columns+'}\n\\toprule\n'+
            header+' \\\\\n\\midrule\n'+'\n'.join(' & '.join(row)+' \\\\' for row in rows)+
            '\n\\bottomrule\n\\end{tabular}\n')
    rows=[]
    for model,label in [('qwen35','Qwen3.5 (multi-seed)'),('qwen36','Qwen3.6'),('glm','GLM-5.3')]:
        for method in ['Base','FCD']:
            values=[f"{100*results[key]['base_mean' if method=='Base' else 'method_mean']:.2f}"
                    if model=='qwen35' else f"{100*cells[model+'|'+bench+'|'+method]['mean']:.2f}"
                    for bench,key,_ in ORDER]
            rows.append([label if method=='Base' else '',method]+values)
    table('main_results.tex','llrrrr',
        'Backbone & Method & TB2.1 & ClawArena-Team & SkillsBench & AutomationBench',rows)
    legacy=json.loads((P/'data/paired_uncertainty.json').read_text())['results']
    rows=[]
    for model,label in [('qwen35',None),('qwen36','Qwen3.6'),('glm','GLM-5.3')]:
        for bench,key,_ in ORDER:
            if model=='qwen35':
                v=results[key];delta=v['delta'];lo,hi=v['ci95']
                row_label = f"Qwen3.5 ({len(v['seeds'])} seeds)"
            else:
                v=next(v for v in legacy if v['model']==model and v['benchmark']==bench)
                delta,lo,hi=v['delta'],v['lower'],v['upper']
                row_label = label
            rows.append([row_label,bench,f'{100*delta:+.2f}',f'[{100*lo:+.2f}, {100*hi:+.2f}]'])
    table('paired_uncertainty.tex','llrr',
        r'Backbone & Benchmark & FCD $-$ Base (pp) & 95\% interval',rows)
    macros=[]
    for _,key,short in ORDER:
        for field,suffix in [('base_mean','Base'),('method_mean','Ours'),('delta','Gain')]:
            macros.append('\\newcommand{\\QThree'+short+suffix+'}{'+f'{100*results[key][field]:.2f}'+'}')
    macros.extend([
        f'\\newcommand{{\\QThreeClawStatic}}{{{100*CLAW_CONFIRM_STATIC_MEAN:.2f}}}',
        f'\\newcommand{{\\QThreeClawConfirmOurs}}{{{100*CLAW_CONFIRM_FCD_MEAN:.2f}}}',
        f'\\newcommand{{\\QThreeClawStaticGain}}{{{100*(CLAW_CONFIRM_FCD_MEAN-CLAW_CONFIRM_STATIC_MEAN):.2f}}}',
    ])
    (P/'numbers_three_seed.tex').write_text('\n'.join(macros)+'\n')
    rows=[]
    for bench,key,_ in ORDER:
        v=results[key];lo,hi=v['ci95']
        rows.append([bench,', '.join(map(str,v['seeds'])),f"{100*v['base_mean']:.2f}",
            f"{100*v['method_mean']:.2f}",f"{100*v['delta']:+.2f}",f'[{100*lo:+.2f}, {100*hi:+.2f}]'])
    table('three_seed_details.tex','llrrrr',
        r'Benchmark & Seeds & Base & FCD & Gain (pp) & 95\% interval',rows)


if __name__=='__main__':render()
