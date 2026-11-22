"""Current campaign results, including unfinished and explicitly gated jobs."""
import csv
from datetime import datetime, timezone
import html
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import report_completed_models_round453 as prior
from scripts.queue_skills_tuning_round416 import read,write

A=ROOT/'artifacts'
DEST=A/'recovery_round457_20261101/results'


def main():
    prior.ROWS.clear()
    prior.collect()
    rows=prior.ROWS
    sources={r['source'] for r in rows}
    catalogs=[('Qwen3.5',read(A/'eight_node_round428_20261030/registration.json')['jobs']),
        (None,read(A/'experiment_window_round455_20261031/registration.json')['jobs']),
        ('GLM-5.3',read(A/'glm_baselines_round403_20261027/plan.json')['jobs'])]
    for model,jobs in catalogs:
        for j in jobs:
            folder=Path(j.get('folder',str(A/'glm_baselines_round403_20261027/jobs'/j['id'])))
            actual_model=model or {'qwen3.5':'Qwen3.5','qwen3.6':'Qwen3.6','glm':'GLM-5.3'}[j['model']]
            planned=j.get('planned',j.get('tasks',0))
            if isinstance(planned,list):planned=len(planned)
            base=dict(model=actual_model,method=j.get('policy',j.get('research_policy',j['id'])),
                seed=j.get('seed',read(folder/'job.json').get('seed')),job_id=j['id'],note=j.get('recovery457_note',''),
                observe_only=j.get('observe_only',False),paused=j.get('paused',False))
            if j.get('kind')=='paper':base['note']='Paper adapter audit unfinished; preserve existing partial results. '+base['note']
            score=folder/'terminal_scores.json';manifest=folder/'manifest.json';report=folder/'report.json'
            split_manifests=sorted(folder.glob('stream*/manifest.json')) if j.get('kind')=='paper' else []
            split_reports=sorted(folder.glob('stream*/report.json')) if j.get('kind')=='paper' else []
            result=None
            if score.exists():
                d=read(score);result=dict(benchmark='TB2.1',valid=d['valid'],planned=d['planned'],passed=d['passed'],source=str(score))
            elif manifest.exists() or split_manifests:
                values={}
                for part in [manifest] if manifest.exists() else split_manifests:
                    for r in read(part).get('rows',[]):
                        if r.get('valid'):values.setdefault(r['task'],r)
                values=list(values.values())
                result=dict(benchmark='SkillsBench',valid=len(values),planned=planned,
                    passed=sum(r['reward']==1 for r in values),
                    mean_reward=sum(r['reward'] for r in values)/len(values) if values else None,source=str(manifest) if manifest.exists() else str(folder))
            elif report.exists() or split_reports:
                d=read(report) if report.exists() else {
                    key:sum(read(part)[key] for part in split_reports)
                    for key in ['rounds_total','rounds_pass','scenarios_count']}
                if 'rounds_total' in d:
                    audio='audio' in j['id'];full=planned==40
                    expected=252 if full else 131 if audio else 121
                    status=read(folder/'terminal.json') or read(folder/'status.json')
                    result=dict(benchmark='Claw全量' if full else 'Claw音频' if audio else 'Claw非音频',
                        valid=d['rounds_total'],planned=expected,passed=d['rounds_pass'],scenarios=d['scenarios_count'],
                        status='completed' if status.get('phase')=='finished' else 'pending_validation',source=str(report) if report.exists() else str(folder))
            if result is None:
                result=dict(benchmark=j.get('benchmark',j.get('kind')),valid=0,planned=planned,passed=0,
                    status='gated_or_not_started',source=str(folder))
            source=result['source']
            if source in sources:continue
            result.update(base)
            result.setdefault('status','completed' if result['valid']==result['planned'] else 'partial')
            result['pass_rate']=result['passed']/result['valid'] if result['valid'] else None
            sources.add(source);rows.append(result)
    # Keep the paused AutomationBench revisions visible without reviving them.
    for j in read(A/'automationbench_round439_20261031/registration.json')['arms']:
        p=Path(j['folder'])/'selected_results.json'
        if str(p) in sources or not p.exists():continue
        d=read(p);rows.append(dict(model='Qwen3.5',benchmark='AutomationBench',method=j['policy'],seed=111,
            valid=d['valid'],planned=d['planned'],passed=d['passed'],pass_rate=d['passed']/d['valid'] if d['valid'] else None,
            status='paused' if j.get('paused') else 'completed' if d['valid']==d['planned'] else 'partial',source=str(p),
            note=j.get('pause_reason',j.get('pilot_gate',''))))
    # The original report includes fixed_explore audio twice from its catalog.
    unique={}
    for row in rows:unique.setdefault((row['source'],row['model'],row['method'],str(row['seed'])),row)
    rows=list(unique.values())
    snapshot=dict(at=datetime.now(timezone.utc).isoformat(),rows=rows,
        scope='Existing ten Qwen services and GLM service; registered primary, controls, components, pilots, paper adapters and historical references.',
        notes=['First valid outcomes including zero retained; incomplete runs are not final full-benchmark rates.',
            'Claw rates use rounds; SkillsBench also records mean reward.',
            'Historical controls and subset-derived native-seed comparisons retain their provenance in notes.',
            'Full round coverage with historical transport errors remains pending_validation.',
            'Paused/rejected AutomationBench arms and unaudited paper adapters are not automatically resumed.'])
    DEST.mkdir(parents=True,exist_ok=True);write(DEST/'results.json',snapshot)
    fields=['model','benchmark','method','seed','status','valid','planned','passed','pass_rate','mean_reward','scenarios','job_id','source','note']
    for name,subset in [('all_results.csv',rows),('completed_results.csv',[r for r in rows if r['status']=='completed'])]:
        with (DEST/name).open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fields,extrasaction='ignore');writer.writeheader();writer.writerows(subset)
    columns=fields[:10]
    table='<table><tr>'+''.join('<th>'+k+'</th>' for k in columns)+'</tr>'
    for r in rows:
        table+='<tr>'+''.join('<td>'+html.escape(f'{r[k]:.2%}' if k in ['pass_rate','mean_reward'] and r.get(k) is not None else str(r.get(k,'')))+'</td>' for k in columns)+'</tr>'
    table+='</table>'
    (DEST/'report.html').write_text('<!doctype html><meta charset="utf-8"><title>实验恢复与结果汇总</title><style>body{font:14px sans-serif;margin:24px}table{border-collapse:collapse}th,td{border:1px solid #ddd;padding:6px;text-align:left}tr:nth-child(even){background:#f6f6f6}</style><h1>实验结果汇总</h1><p>'+snapshot['at']+'</p><p>partial：未完成；pending_validation：覆盖齐全、历史请求异常待核验；gated_or_not_started：受前置条件限制或未开始；paused：此前已暂停。</p>'+table)
    print('Saved',len(rows),'result rows to',DEST)


if __name__=='__main__':main()
