"""Export completed paired pilot results separately from incomplete replications."""
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT=Path('/cpfs01/pnx/power_agent')
sys.path.insert(0,str(ROOT))
from scripts.summarize_research_supplement_round326 import job_values, paired_interval


def main():
    campaign=ROOT/'artifacts/research_supplement_round326_20261021'
    base=campaign/'jobs/01_clawarena_fixed_base_s111'
    method=ROOT/'artifacts/clawarena_method_affected_round329_20261021/combined'
    values={a:job_values(p,dict(benchmark='clawarena')) for a,p in [('base',base),('method',method)]}
    comparison=json.loads((method/'comparison_with_base.json').read_text())
    claw_interval=paired_interval({0:values['method']},{0:values['base']},'clawarena',draws=20000)
    pointer=json.loads((ROOT/'artifacts/skillsbench_current_run.json').read_text())
    rows=json.loads((Path(pointer['directory'])/'manifest.json').read_text())['rows']
    skills={a:{r['task']:(r['reward'],) for r in rows if r['arm']==a and r.get('valid')} for a in ['base','thought05']}
    common=sorted(set(skills['base'])&set(skills['thought05']))
    skill_interval=paired_interval({0:skills['thought05']},{0:skills['base']},'skillsbench',draws=20000)
    table=[]
    for metric in ['SMS','TCR']:
        b=comparison['scores']['base']['paper'][metric];m=comparison['scores']['method']['paper'][metric]
        table.append(dict(benchmark='ClawArena-Team',scope='19 scenarios / 121 rounds',metric=metric,
            base_percent=100*b,method_percent=100*m,delta_pp=100*(m-b)))
    b=sum(skills['base'][u][0] for u in common)/len(common);m=sum(skills['thought05'][u][0] for u in common)/len(common)
    table.append(dict(benchmark='SkillsBench',scope=f'{len(common)} paired tasks',metric='Official reward',base_percent=100*b,method_percent=100*m,delta_pp=100*(m-b)))
    tb_method_source=ROOT/'artifacts/tb21_analysis_hybrid_missing_refill_round302_20261018.json'
    tb_base_source=ROOT/'artifacts/tb21_analysis_qwen35_missing_scores_refill_round289_20261018.json'
    tb_method=json.loads(tb_method_source.read_text())
    tb_base=json.loads(tb_base_source.read_text())
    tb_left={r['task']:(float(r['reward']==1),) for r in tb_method['records'] if r['arm']=='hybrid_thought05' and r['valid']}
    tb_right={r['task']:(float(r['reward']==1),) for r in tb_base['records'] if r['arm']=='native_stats' and r['valid']}
    tb_common=sorted(set(tb_left)&set(tb_right))
    b=sum(tb_right[t][0] for t in tb_common)/len(tb_common)
    m=sum(tb_left[t][0] for t in tb_common)/len(tb_common)
    table.insert(0,dict(benchmark='TerminalBench 2.1',scope=f'{len(tb_common)} paired tasks',metric='Success rate',base_percent=100*b,method_percent=100*m,delta_pp=100*(m-b)))
    tb_interval=paired_interval({0:tb_left},{0:tb_right},'skillsbench',draws=20000)
    result=dict(at=datetime.now(timezone.utc).isoformat(),table=table,
        pilot_status='Completed paired single-run comparisons. Claw method is the corrected unseeded pilot; it is not the unfinished registered seed-111 method replicate.',
        source=dict(claw_base=str(base),claw_method=str(method),skills=str(pointer['directory']),terminalbench_method=str(tb_method_source),terminalbench_base=str(tb_base_source)),
        uncertainty=dict(clawarena_sms=claw_interval,skillsbench_reward=skill_interval,terminalbench_success=tb_interval),
        caveats=['All three paired cluster bootstrap 95% intervals include zero.',
                 'TerminalBench is historical exploratory evaluation of three variants; hybrid_thought05 is one variant, not an independently confirmed winner.',
                 'TerminalBench baseline is native_stats with its historical sampling configuration; do not imply identical Base settings across benchmarks.',
                 'Intervals reflect sampled tasks/scenarios within one run; they do not establish seed robustness.',
                 'Claw covers 19 runnable scenarios; Skills covers 77 tasks with paired valid outcomes, not complete benchmarks.',
                 'Original feedback revision retained on 17 Claw pilot scenarios; 2 affected scenarios replaced with first valid corrected reruns.',
                 'Do not report incomplete diagnostic subsets as full-set results.',
                 'No completed ablations, cross-model evidence or matched cost-efficiency conclusion yet.'],
        management_components=comparison['scores'])
    d=ROOT/'artifacts/paper_evidence_round334_20261022';d.mkdir(exist_ok=True)
    (d/'evidence.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    with (d/'results.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(table[0]));writer.writeheader();writer.writerows(table)
    lines=[r'\begin{tabular}{llrrr}',r'Benchmark & Metric & Base & Ours & $\Delta$ (pp) \\',r'\hline']
    for row in table:
        lines.append(f"{row['benchmark']} & {row['metric']} & {row['base_percent']:.2f} & {row['method_percent']:.2f} & {row['delta_pp']:+.2f} "+r'\\')
    lines += [r'\end{tabular}',r'% Single-run paired pilot results; see evidence.json for coverage, provenance and uncertainty.']
    (d/'table.tex').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(table=table,claw_sms_ci_pp=[100*x for x in claw_interval['ci95']],skills_reward_ci_pp=[100*x for x in skill_interval['ci95']],directory=str(d)),ensure_ascii=False))


if __name__=='__main__':main()
