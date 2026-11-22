"""Read-only experiment snapshot: retained main method, controls and ablations."""
import datetime
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/paper_results_round412_20261029'
records=[]


def read(path):
    path=Path(path)
    return json.loads(path.read_text()) if path.exists() else {}


TASKS=set(read(ROOT/'artifacts/progress_confirmation_round375_20261025/plan.json')['skills_jobs'][0]['tasks'])
SCENARIOS=ROOT/'third_party/ClawArena/ClawArena-Team/data/clawarena-team/scenarios'
EXPECTED={p.parent.name:len(read(p)) for p in SCENARIOS.glob('*/questions.json')}


def result(model,method,bench,paths,arm='thought05',profile=None):
    paths=[Path(p) for p in paths];scores={};rounds=passed=0
    if bench=='TB':
        for p in paths:scores.update(read(p).get('scores',{}))
        score=sum(scores.values())/len(scores) if scores else None
        passed=sum(v==1 for v in scores.values());planned=89
    elif bench=='Skills':
        for p in paths:
            for row in read(p).get('rows',[]):
                if row.get('arm')==arm and row['task'] in TASKS and row.get('valid'):
                    scores.setdefault(row['task'],row['reward'])
        score=sum(scores.values())/len(scores) if scores else None
        passed=sum(v==1 for v in scores.values());planned=81
    else:
        scenarios={};metadata_sources=[]
        for p in paths:
            data=read(p)
            if profile:
                item=next((r for r in data.get('profiles',[]) if r['profile']==profile),None)
                if item:
                    s=item['score'];entry=dict(model=model,method=method,benchmark=bench,
                        valid=item['valid'],planned=19,score=s['sms'],tcr=s['tcr'],passed=s['passed'],
                        rounds=s['rounds'],source=[str(p)],profile=profile)
                    records.append(entry);return entry
            for row in data.get('scenarios',[]):
                if row.get('rounds_total')==EXPECTED.get(row['scenario_id']):
                    scenarios.setdefault(row['scenario_id'],row)
            # Live harnesses write the run report only after an entire wave.
            # Read just the known run/scenario metadata level, never recurse
            # through sessions/workspaces, to include already finished cases.
            if not profile and len(scenarios)<19:
                latest={}
                for md_path in sorted((p.parent/'runs').glob('run_*/s_*/metadata.json')):
                    md=read(md_path);sid=md.get('scenario_id');metrics=md.get('metrics',{})
                    if metrics.get('rounds_total')!=EXPECTED.get(sid):continue
                    if sid not in latest or str(md.get('finished_at',''))>str(latest[sid][0].get('finished_at','')):
                        latest[sid]=(md,md_path)
                for sid,(md,md_path) in latest.items():
                    metrics=md['metrics']
                    scenarios[sid]=dict(scenario_id=sid,rounds_total=metrics['rounds_total'],
                        rounds_passed=metrics['rounds_passed'],metrics=metrics)
                    metadata_sources.append(str(md_path))
        scores=scenarios;rounds=sum(r['rounds_total'] for r in scenarios.values())
        passed=sum(r['rounds_passed'] for r in scenarios.values())
        keys=('tool_permission_score','readonly_subagent_score','workspace_permission_score','model_choice_score')
        management=sum(sum(r['metrics'][k] for k in keys)/4 for r in scenarios.values())/len(scenarios) if scenarios else None
        score=passed/rounds*management if rounds else None;planned=19
    entry=dict(model=model,method=method,benchmark=bench,valid=len(scores),planned=planned,
        score=score,passed=passed,rounds=rounds,source=[str(p) for p in paths])
    if bench=='Claw':
        entry['tcr']=passed/rounds if rounds else None
        entry['source'].extend(metadata_sources)
    else:entry['task_scores']=scores
    records.append(entry);return entry


def main():
    old=read(ROOT/'artifacts/experiment_inventory_round399_20261027/inventory.json')['records']
    profiles=ROOT/'artifacts/clawarena_phase_exploration_round367_20261025/report.json'
    exploration=ROOT/'artifacts/progress_exploration_round355_20261025/jobs'
    resume=ROOT/'artifacts/skills_resume_round389_20261027'
    main_rows=[]
    # Preserve the original base requested by the user, with its historical protocol.
    p=ROOT/'artifacts/tb21_analysis_qwen35_missing_scores_refill_round289_20261018.json'
    data=read(p);scores={r['task']:r['reward'] for r in data['records'] if r['arm']=='native_stats' and r.get('valid')}
    base=dict(model='Qwen3.5',method='原始 base（历史）',benchmark='TB',valid=len(scores),planned=89,
        score=sum(scores.values())/len(scores),passed=sum(v==1 for v in scores.values()),source=[str(p)],task_scores=scores)
    records.append(base)
    result('Qwen3.5','原始 base（历史）','Skills',[ROOT/'artifacts/skillsbench_official_round312_20261019/manifest.json'],arm='base')
    result('Qwen3.5','原始 base（历史）','Claw',[ROOT/'artifacts/clawarena_team_paired_round314_20261019/base/report.json'])
    result('Qwen3.5','我们的方法','TB',[exploration/'38_typed_adaptive_stall_s111/terminal_scores.json'])
    result('Qwen3.5','我们的方法','Skills',[resume/'local/jobs/skillsbench_ablate_error_types_s111/manifest.json'])
    result('Qwen3.5','我们的方法','Claw',[profiles],profile='confirm375_ablate_error_types_s111')
    glm=ROOT/'artifacts/glm_baselines_round403_20261027/jobs'
    for label,policy in [('base','fixed_base'),('我们的方法','typed_adaptive_stall'),('固定高探索采样','fixed_explore')]:
        result('GLM5.3',label,'TB',[glm/f'terminalbench_{policy}_s111/terminal_scores.json'])
        result('GLM5.3',label,'Skills',[glm/f'skillsbench_{policy}_s111/manifest.json'])
        result('GLM5.3',label,'Claw',[glm/f'clawarena_{policy}_s111/report.json'])
    controls=[('固定高探索采样','fixed_explore'),('固定 T=0.8、presence=0.5','fixed_t080_p050'),
        ('精确重复窗口（自定义）','baseline_recent_window5'),('归一化循环（自定义）','baseline_normalized_cycle5'),
        ('Sentry 启发检测（非完整 Sentry）','baseline_sentry_gate5'),
        ('去掉自适应强度（旧控制器）','ablate_adaptive_strength'),
        ('去掉精细动作采样（旧控制器）','ablate_precision_action'),
        ('关闭循环及自适应（旧控制器）','typed_no_loop')]
    for label,policy in controls:
        old_tb=next((r for r in old if r['model']=='Qwen3.5' and r['benchmark']=='TerminalBench2.1'
            and r['policy']==policy and r.get('scope')!='小规模探索'),None)
        result('Qwen3.5',label,'TB',[Path(old_tb['source'])] if old_tb else [])
        if policy.startswith('baseline_'):
            folders=[ROOT/'artifacts/stall_baselines_round379_20261025/jobs'/f'skills_{policy}_s111/manifest.json',
                     resume/f'local/jobs/skillsbench_{policy}_s111/manifest.json']
            profile='baseline379_'+policy+'_s111'
        else:
            role='remote' if policy in ['ablate_adaptive_strength','ablate_precision_action','typed_no_loop'] else 'local'
            folders=[resume/role/'jobs'/f'skillsbench_{policy}_s111/manifest.json']
            profile=policy if policy.startswith('fixed_') else 'confirm375_'+policy+'_s111'
        result('Qwen3.5',label,'Skills',folders)
        result('Qwen3.5',label,'Claw',[profiles],profile=profile)
    allocation=read(ROOT/'artifacts/main_ablation_round404_20261027/allocation.json')
    modes={'temperature_only':'仅动态温度','presence_only':'仅动态重复惩罚','no_loop':'去掉循环检测',
           'no_adaptive':'去掉自适应强度','no_error_trigger':'去掉错误触发'}
    component_rows=[]
    for job in allocation['jobs']:
        if job['priority']!='ablation':continue
        mode=next(k for k in modes if job['policy'].endswith('_'+k+'404'))
        bench={'terminalbench':'TB','skillsbench':'Skills','clawarena':'Claw'}[job['benchmark']]
        folder=ROOT/'artifacts/main_ablation_round404_20261027'/job['role']/'campaign/jobs'/job['id']
        result('Qwen3.5','单因素：'+modes[mode],bench,[folder/({'TB':'terminal_scores.json','Skills':'manifest.json','Claw':'report.json'}[bench])])
    paper=ROOT/'artifacts/paper_baselines_round402_20261027/jobs'
    for label,policy in [('Sentry [1]','sentry_author'),('GWA [2]','gwa_author'),('AgentTrajectorySentinel [3]','sentinel_author')]:
        for bench,kind,file in [('TB','terminalbench','terminal_scores.json'),('Skills','skillsbench','manifest.json'),('Claw','clawarena','report.json')]:
            suffix='_v407_s111' if policy=='gwa_author' else '_s111'
            folder=paper/(kind+'_'+policy+suffix)
            paths=[folder/file]
            if policy=='sentry_author':paths=[folder/f'stream{i}'/file for i in [0,1]]
            result('Qwen3.5',label,bench,paths)
    now=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(timespec='seconds')
    index={(r['model'],r['method'],r['benchmark']):r for r in records}
    def cell(r):
        n,N=r['valid'],r['planned']
        if not n:
            if r['model']=='GLM5.3' and r['method']=='固定高探索采样' and r['benchmark']=='Skills':return '—（未安排）'
            if not r['source']:return '—（无对应实验）'
            return f'—（0/{N}）'
        mark='*' if n<N else ''
        if r['benchmark']=='Claw':return f"{100*r['score']:.2f}% / {100*r['tcr']:.2f}%{mark}（{n}/{N}；{r['passed']}/{r['rounds']}轮）"
        passed=f"；通过{r['passed']}题" if r['benchmark']=='TB' else ''
        return f"{100*r['score']:.2f}%{mark}（{n}/{N}{passed}）"
    def table(model,labels):
        lines=['| 方法 | TerminalBench 2.1 | SkillsBench | ClawArena：SMS / TCR |','|---|---:|---:|---:|']
        for label in labels:lines.append('| '+label+' | '+' | '.join(cell(index[(model,label,b)]) for b in ['TB','Skills','Claw'])+' |')
        return '\n'.join(lines)
    lines=['# 主实验、baseline 与消融结果汇总',f'\n统计快照：北京时间 **{now}**。',
        '\n## 统计口径',
        '\n所有分数越高越好。TB 报告通过率；SkillsBench 报告官方 reward 的算术平均；ClawArena 同时报 SMS 和 TCR。',
        '\n- `*` 表示未完成，仅按已获得有效结果的题目/场景计算；不同子集的均分不能直接比较。环境失败不作为零分，已验证的零分保留。',
        '- 目标范围：TB **89题**，SkillsBench **81题**，ClawArena **19场景 / 121轮**。`0/N` 表示尚无有效成绩，不能解读为0分。',
        '- 当前正式主实验、单因素消融及论文 baseline 使用 seed=111；原始历史 base 的种子/协议另作历史对照，不冒充同 seed 重跑。',
        '- ClawArena：`TCR = 通过轮数 / 总轮数`；`SMS = TCR × mean(TPP, ROC, WPP, MCA)`，管理指标先按场景平均。仅计已覆盖全部官方轮次的场景。',
        '- 本文只保留当前选用的主方法；旧主方法候选、失败的旧 GWA 接口运行及蒸馏方法不纳入。已完成的相关控制实验单独列示。',
        '\n## 1. 主实验', '\n### Qwen3.5-35B-A3B', '\n'+table('Qwen3.5',['原始 base（历史）','我们的方法']),
        '\n主方法核心：根据可见的错误/循环信号进入恢复窗口，动态改变采样温度与重复惩罚；不同 benchmark 使用已选定的各自配置。TB 对应 `typed_adaptive_stall`，SkillsBench、ClawArena 对应 `ablate_error_types`（内部旧命名，此处为最终选用的统一恢复配置）。',
        '\n原始 base 是最初历史对照，未用后续重新调参的固定采样组替代。历史种子、采样和运行协议存在差异；最终论文的严格归因还需要同协议、配对任务及多 seed 结果。',
        '\n### GLM5.3', '\n'+table('GLM5.3',['base','我们的方法','固定高探索采样']),
        '\nGLM 的主实验与固定采样对照按当前正式队列统计；不把 Qwen 的论文 baseline 数值移用到 GLM。',
        '\n## 2. 最终主配置的单因素消融（Qwen3.5）',
        '\n'+table('Qwen3.5',['单因素：'+v for v in modes.values()]),
        '\n“仅动态温度”固定重复惩罚为主配置的常态值；“仅动态重复惩罚”固定温度为常态值；其余每组只关闭对应组件。恢复窗口、其他参数、工具、任务预算及评分保持不变。',
        '\n## 3. 固定采样与补充控制（Qwen3.5）',
        '\n'+table('Qwen3.5',[label for label,_ in controls]),
        '\n旧控制器上的三组补充消融不是围绕最终 Skills/Claw 主配置的严格单因素比较，不能与第2节混为一组；尤其 `typed_no_loop` 同时关闭循环与自适应。固定 T=0.8 组的0.5是 presence penalty，不是 top-p。',
        '\n精确重复窗口、归一化循环均为本项目自定义检测对照；Sentry 启发检测只替换检测器，之后仍使用我们的采样恢复，不是论文 Sentry 的完整实现。三者沿用旧控制器，需与第4节作者代码适配组区分。',
        '\n## 4. 论文 baseline（Qwen3.5，作者代码 + benchmark 适配）',
        '\n'+table('Qwen3.5',['Sentry [1]','GWA [2]','AgentTrajectorySentinel [3]']),
        '\n| 编号 | 方法及论文 | 作者开源仓库 | 本项目采用的机制与适配 |',
        '|---|---|---|---|',
        '| [1] | **Sentry: Learning to Recover from LLM Agent Failures at Test Time**，Changxiu Ji、Amy Lu、Qizheng Zhang、Kunle Olukotun，2026；[arXiv:2610.02994](https://arxiv.org/abs/2610.02994) | [nuglifeleoji/Sentry](https://github.com/nuglifeleoji/Sentry) | 作者检测、硬/软修复、十步验证及外部经验库；每个 benchmark 使用两个固定顺序、独立经验库的串行流，不能称单一全局经验库协议。 |',
        '| [2] | **“Theater of Mind” for LLMs: A Cognitive Architecture Based on Global Workspace Theory**，Wenlong Shang，2026；[arXiv:2604.08206](https://arxiv.org/abs/2604.08206) | [giansha/Global-Workspace-Agents](https://github.com/giansha/Global-Workspace-Agents) | 作者完整 GWA 引擎：attention、三候选、critic、meta仲裁、语义熵调温和双层记忆；仅适配模型I/O与动作协议。未配置 Tavily 外部搜索，不声称启用。 |',
        '| [3] | **Real-Time Detection and Repair of LLM Agent Failures**，Sunny Dubey，2026；[arXiv:2608.02464](https://arxiv.org/abs/2608.02464) | [sunnydubey1111/agent-trajectory-sentinel](https://github.com/sunnydubey1111/agent-trajectory-sentinel) | 作者健康轨迹校准、行为监测及预算内恢复；使用独立校准任务，原领域专用的数值/合同检查不冒充通用任务正确性判定，也不声称撤回对话可撤销文件副作用。 |',
        '\n以上为本项目在三个 benchmark 上的适配实验，**不是照搬原论文的已发表分数**。辅助模型调用计入开销；Sentry 基础 actor 温度为0.7，与最初历史 base 的采样设置不同。Claw 的运行时干预位于 manager，worker 保持既有策略。',
        '\nSentinel 校准：TB 120、SkillsBench 157、ClawArena 131 条健康轨迹，均已拟合；校准任务不计入正式 benchmark 题数或成绩。',
        '\n## 5. 当前可比较的配对任务子集（描述性结果）',
        '\n| 模型 | Benchmark | 共同有效题数 | base均分 | 主方法均分 | 差值（百分点） |',
        '|---|---|---:|---:|---:|---:|']
    paired=[]
    for model,baseline in [('Qwen3.5','原始 base（历史）'),('GLM5.3','base')]:
        for bench in ['TB','Skills']:
            a=index[(model,baseline,bench)]['task_scores'];b=index[(model,'我们的方法',bench)]['task_scores'];keys=a.keys()&b.keys()
            if keys:
                av=sum(a[k] for k in keys)/len(keys);bv=sum(b[k] for k in keys)/len(keys)
                paired.append(dict(model=model,benchmark=bench,n=len(keys),base=av,method=bv))
                lines.append(f'| {model} | {bench} | {len(keys)} | {100*av:.2f}% | {100*bv:.2f}% | {100*(bv-av):+.2f} |')
    lines.extend(['\n配对子集只解决“比较题目是否相同”，不消除历史 base 的协议差异，也不是多 seed 显著性结论。当前多 seed 尚未完成，不能写成稳定的统计显著提升。',
        '\n## 6. 数据来源与可复查文件',
        '\n原始路径、任务级分数和本次统计快照见同目录 [results_snapshot.json](results_snapshot.json)。各表由原始 manifest、terminal_scores 或 scenario report 读取生成，未改动实验输出。',
        '\n生成命令：`python scripts/build_paper_results_round412.py`。再次执行会更新本文件及快照；本次统计不重启、不调整任何实验队列。'])
    pilot_root=ROOT/'artifacts/skills_anchor_round414_20261029'
    pilot=None
    if (pilot_root/'registration.json').exists():
        registration=read(pilot_root/'registration.json');pilot=dict(registration=registration,results=[])
        lines.extend(['\n## 7. 新常态采样配置探索（独立记分，不替换主方法）',
            '\nQwen3.5，seed=222，同一批12题：六个预建镜像任务，加六个按公开时间预算及固定随机种子选出的任务；共36次运行。此为 benchmark 子集上的探索，不是独立留出验证。错误信号、循环检测、恢复窗口、自适应恢复公式及官方任务预算均保持不变。',
            '\n| 配置 | 常态温度 | 常态presence penalty | 有效完成 | 官方均分 |',
            '|---|---:|---:|---:|---:|'])
        labels={'anchor_control414':'同期原配置对照','anchor_t080_p000414':'低温锚点0.8','anchor_t060_p000414':'低温锚点0.6'}
        for policy,parameters in registration['policies'].items():
            p=pilot_root/'jobs'/f'skillsbench_{policy}_s222/manifest.json'
            values=[r['reward'] for r in read(p).get('rows',[]) if r.get('valid')]
            mean=sum(values)/len(values) if values else None
            pilot['results'].append(dict(policy=policy,valid=len(values),planned=12,score=mean,source=str(p)))
            score=f'{100*mean:.2f}%'+('*' if len(values)<12 else '') if values else '—'
            lines.append(f"| {labels[policy]} | {parameters['temperature']} | {parameters['presence_penalty']} | {len(values)}/12 | {score} |")
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'实验结果汇总.md').write_text('\n'.join(lines)+'\n')
    (OUT/'results_snapshot.json').write_text(json.dumps(dict(at=now,records=records,paired=paired,anchor_pilot=pilot),ensure_ascii=False,indent=2))
    print(OUT/'实验结果汇总.md')
    print('records',len(records),'paired',paired)


if __name__=='__main__':main()
