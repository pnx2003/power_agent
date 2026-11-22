"""Snapshot registered full-benchmark results, keeping partial and diagnostic runs separate."""
import csv
from datetime import datetime, timezone
import html
import json
from pathlib import Path

ROOT = Path('/cpfs01/pnx/power_agent')
A = ROOT / 'artifacts'
DEST = A / 'completed_results_report_round453_20261031'
ROWS = []


def read(p):
    return json.loads(Path(p).read_text())


def add(model, benchmark, method, seed, valid, planned, passed, source, mean=None, status=None, note='', **extra):
    ROWS.append(dict(model=model, benchmark=benchmark, method=method, seed=seed,
        valid=valid, planned=planned, passed=passed,
        pass_rate=passed/valid if valid else None, mean_reward=mean,
        status=status or ('completed' if valid==planned else 'partial'),
        source=str(Path(source).resolve()), note=note, **extra))


def tb(model, method, seed, folder, **kw):
    path=Path(folder)/'terminal_scores.json'
    if not path.exists(): return
    s=read(path)
    add(model,'TB2.1',method,seed,s['valid'],s['planned'],s['passed'],path,**kw)


def skills(model, method, seed, folder, **kw):
    path=Path(folder)/'manifest.json'
    if not path.exists(): return
    selected={}
    for row in read(path)['rows']:
        if row.get('valid'): selected.setdefault(row['task'],row)
    vals=list(selected.values())
    add(model,'SkillsBench',method,seed,len(vals),81,sum(r['reward']==1 for r in vals),path,
        mean=sum(r['reward'] for r in vals)/len(vals) if vals else None,**kw)


def claw(model, method, seed, folder, audio=False, status=None, **kw):
    path=Path(folder)/'report.json'
    if not path.exists(): return
    d=read(path);expected=131 if audio else 121
    add(model,'Claw音频' if audio else 'Claw非音频',method,seed,
        d['rounds_total'],expected,d['rounds_pass'],path,status=status,
        scenarios=d['scenarios_count'],official_SMS=d.get('composite',{}).get('SMS'),**kw)


def collect():
    reg=read(A/'eight_node_round428_20261030/registration.json')
    # Each current registered job has one canonical result folder, including
    # jobs that ran on the retired node189. Never select the best duplicate.
    for j in reg['jobs']:
        if j['kind']!='registered': continue
        folder=Path(j['folder']);policy=j['policy'];seed=j['seed']
        if j['benchmark']=='terminalbench': tb('Qwen3.5',policy,seed,folder)
        elif j['benchmark']=='skillsbench' and policy!='fixed_base': skills('Qwen3.5',policy,seed,folder)
        elif j['benchmark']=='clawarena': claw('Qwen3.5',policy,seed,folder)
    tb('Qwen3.5','主方法 typed_adaptive_stall',111,A/'progress_exploration_round355_20261025/jobs/38_typed_adaptive_stall_s111')
    tb('Qwen3.5','fixed_explore',111,A/'research_supplement_round326_20261021/official_scoring_round372/jobs/53_terminalbench_fixed_explore_s111')
    tb('Qwen3.5','静态 fixed_t080_p050',111,A/'progress_exploration_round355_20261025/jobs/26_fixed_t080_p050_s111')
    for j in reg['jobs']:
        if j['kind']=='historical':
            label='主方法 ablate_error_types / main_skills404' if j['policy']=='ablate_error_types' else '历史 '+j['policy']
            skills('Qwen3.5',label,j['seed'],j['folder'])
    # Historical base plus its disjoint missing-only refill, restricted to the
    # same81 tasks. Existing valid outcomes, including zeros, always win.
    target=set(read(A/'eight_node_round428_20261030/skills_adaptation/plan.json')['tasks']['skillsbench'])
    base={}
    original=A/'skillsbench_official_round312_20261019/manifest.json'
    refill=A/'main_ablation_round404_20261027/local/campaign/jobs/skillsbench_fixed_base_s111/manifest.json'
    for path,arm in [(original,'base'),(refill,None)]:
        for row in read(path)['rows']:
            if row.get('valid') and row['task'] in target and (arm is None or row['arm']==arm): base.setdefault(row['task'],row)
    vals=list(base.values())
    add('Qwen3.5','SkillsBench','Base（历史＋缺口补齐）','历史未登记；补齐111',len(vals),81,
        sum(r['reward']==1 for r in vals),original,mean=sum(r['reward'] for r in vals)/len(vals),
        note='First valid historical base plus disjoint refill; not best-of. Refill: '+str(refill))
    # The phase-exploration summary has full19-scenario results; its SMS is a
    # derived metric, so report only comparable round-pass counts here.
    phase=A/'clawarena_phase_exploration_round367_20261025/report.json'
    keep={'fixed_explore','action_presence0','fixed_t080_p050','typed_adaptive_stall',
          'confirm375_typed_no_loop_s111','confirm375_ablate_error_types_s111',
          'confirm375_ablate_adaptive_strength_s111','confirm375_ablate_precision_action_s111'}
    for row in read(phase)['profiles']:
        if row['profile'] not in keep or row.get('valid')!=19: continue
        s=row['score'];label=('主方法 ablate_error_types / main_claw404' if row['profile']=='confirm375_ablate_error_types_s111' else '历史 '+row['profile'])
        add('Qwen3.5','Claw非音频',label,row['seed'],s['rounds'],121,s['passed'],phase,scenarios=19,
            note='Round pass rate only; do not mix the phase summary derived SMS with official composite SMS.')
    claw('Qwen3.5','Base（历史）','未登记',A/'clawarena_team_paired_round314_20261019/base',
        note='Historical baseline does not establish a matched native-seed111 control.')
    coverage=read(A/'claw_audio_completion_round438_20261031/coverage.json')
    for group in coverage['groups']:
        folder=A/'completion_rebalance_round433_20261031/audio_campaign/jobs'/('clawarena_'+group['policy']+'_s111')
        claw('Qwen3.5',group['policy'],111,folder,audio=True,
            status='completed' if group['finished'] else 'pending_validation',
            note='' if group['finished'] else 'Round coverage complete; final infrastructure validity checks unresolved.')
    # GLM minimal main/base and registered fixed-explore controls.
    for folder in (A/'glm_baselines_round403_20261027/jobs').iterdir():
        if not folder.is_dir() or not (folder/'job.json').exists(): continue
        j=read(folder/'job.json');policy=j['policy'];seed=j['seed']
        if folder.name.startswith('terminalbench_'): tb('GLM-5.3',policy,seed,folder)
        elif folder.name.startswith('skillsbench_'): skills('GLM-5.3',policy,seed,folder)
        elif 'audio' not in folder.name: claw('GLM-5.3',policy,seed,folder)
    tb('Qwen3.6','主方法 main_tb404',111,A/'qwen36_tb21_main_round443_20261031/jobs/terminalbench_main_tb404_s111')
    for model in ['qwen3.5','qwen3.6']:
        tb('Qwen3.5' if model=='qwen3.5' else 'Qwen3.6','主方法拥堵筛选重跑',111,
            A/'main_timeout_recovery_round451_20261031'/model/'job',
            note='Failure-selected diagnostic rerun. Never merge into original full-run accuracy.',status='diagnostic_subset')
    # User-run historical Terminus baselines have different settings and error
    # accounting. Retain their own aggregate; never relabel as matched controls.
    for folder in Path('/cpfs01/pnx/terminal-bench-2-1/jobs').glob('tb-2-1-qwen-full*'):
        if not (folder/'config.json').exists() or not (folder/'result.json').exists(): continue
        c=read(folder/'config.json');d=read(folder/'result.json');agent=c['agents'][0]
        if 'Qwen3.6' not in agent.get('model_name',''): continue
        st=d['stats'];ev=next(iter(st.get('evals',{}).values()),{});rewards=ev.get('reward_stats',{}).get('reward',{})
        add('Qwen3.6','TB2.1历史原生基线',folder.name,'未登记',st.get('n_completed_trials',0),89,
            len(rewards.get('1.0',[])),folder/'result.json',
            status='historical_completed_with_errors' if d.get('finished_at') and st.get('n_running_trials')==0 else 'partial',
            note='Original Harbor aggregate; error trials retained by original metric; not matched to current custom agent.',
            errors=st.get('n_errored_trials'),agent_timeout_override=agent.get('override_timeout_sec'),
            reply_max_tokens=agent.get('kwargs',{}).get('llm_kwargs',{}).get('max_tokens'))
    # Automation full base and its incomplete main arms are separate from the
    # fully finished24-task development pilots.
    for arm in ['base','main']:
        path=A/'automationbench_round439_20261031'/arm/'selected_results.json'
        if path.exists():
            d=read(path);add('Qwen3.5','AutomationBench',arm,111,d['valid'],d['planned'],d['passed'],path)


def main():
    collect();DEST.mkdir(parents=True,exist_ok=True)
    snapshot=dict(at=datetime.now(timezone.utc).isoformat(),
        scope='Current registered main/base/component and historical full control series; partial batches and failure-selected reruns separated.',
        metrics='TB: task pass; Skills: reward==1 strict pass and mean reward; Claw: round pass over121 non-audio or131 audio rounds.',
        caveats=['Incomplete batches do not have final full-benchmark accuracy.',
                 'Claw round pass is not scenario full-pass rate.',
                 'Seed333 Skills main-vs-static imports had native seed mismatches; old adapted comparison is not a matched causal estimate.',
                 'No failure-selected rerun scores are merged with original scores.',
                 'The old paired314 Claw base has no verified seed111 registration; the old Skills base is reused with seed111 missing-only refills. Do not claim seed-matched controls from these labels.',
                 'Local TB runs keep task agent/verifier deadlines, use10x environment-build allowance, and usually reserve90s inside sampling; selected infrastructure dependency setup is outside the formal verifier timer.',
                 'Historical Qwen3.6 Terminus baselines differ in harness, errors, time limits and sometimes reply caps.'],rows=ROWS)
    (DEST/'results.json').write_text(json.dumps(snapshot,ensure_ascii=False,indent=2)+'\n')
    fields=['model','benchmark','method','seed','status','valid','planned','passed','pass_rate','mean_reward','scenarios','errors','agent_timeout_override','reply_max_tokens','source','note']
    for filename,rows in [('all_results.csv',ROWS),('completed_results.csv',[r for r in ROWS if r['status'] in ['completed','historical_completed_with_errors']])]:
        with (DEST/filename).open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)
    columns=['model','benchmark','method','seed','status','valid','planned','passed','pass_rate','mean_reward']
    table='<table><thead><tr>'+''.join('<th>'+html.escape(c)+'</th>' for c in columns)+'</tr></thead><tbody>'
    for r in ROWS:
        table+='<tr>'+''.join('<td>'+html.escape(f'{r[c]*100:.2f}%' if c in ['pass_rate','mean_reward'] and r.get(c) is not None else str(r.get(c,'')))+'</td>' for c in columns)+'</tr>'
    table+='</tbody></table>'
    (DEST/'report.html').write_text('<!doctype html><meta charset="utf-8"><title>实验结果汇总</title><style>body{font:15px sans-serif;padding:24px}table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:7px;text-align:left}th{background:#eee}tr:nth-child(even){background:#fafafa}</style><h1>实验结果汇总</h1><p>'+html.escape(snapshot['at'])+'</p><p>completed=完整完成；partial=未完成；pending_validation=待核验；diagnostic_subset=筛选重跑；historical_completed_with_errors=历史原汇总，含运行错误。</p>'+table)
    print('snapshot',snapshot['at'],'rows',len(ROWS))
    for r in ROWS:
        print('|'.join(str(r.get(k,'')) for k in ['model','benchmark','method','seed','status','valid','planned','passed','pass_rate','mean_reward']))


if __name__=='__main__': main()
