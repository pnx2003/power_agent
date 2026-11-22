"""Render the registered study's current evidence without treating partials as final."""
import json
from pathlib import Path

ROOT=Path('/cpfs01/pnx/power_agent');ART=ROOT/'artifacts'
REPORT=ROOT/'reports/prefix_value_validation_round128_20261016.md'

def render(study,settled=False):
    comparisons=study['summaries']['all89']['comparisons']
    labels={'process_value':'过程 value 引导','process_zero':'零强度过程对照','native_base':'原生采样'}
    ready=study['complete'] and settled
    lines=['# Qwen3.5 单路径过程采样验证', '',
        '状态：'+('全量有效结果及进程清理已齐备。' if ready else '进行中，尚未完成充分验证。'),
        f"更新：{study['at']}。有效成绩 {study['valid_scored_trials']}/{study['planned_trials']}；无效终止 {study['invalid_terminal_trials']}。",'',
        '固定方案为89题×3组，同题同seed和端点；Qwen3.5-35B-A3B冻结权重，原任务资源和超时、单回复80k上限。每256个原生token，在top8单token上按 p·exp(4V) 抽一次并立即续写同一路径；没有完整候选池、环境分支或看到成绩后挑选。零强度组保留同样估值调用与top8支持，原生组保留完整原始生成方式。', '',
        '以下三组未完成数可能不同，只表示进度，不能直接比较这些分母的成功率。','',
        '| 组 | 已有效评分 | 成功数 |','|---|---:|---:|']
    resource_path=ART/'inference_resource_policy_amendment_round155_20261016.json'
    if resource_path.exists():
        lines[5:5]=['运行条件修订：2026-10-16 12:27 UTC短暂停保活对照，12:30 UTC起保活在真实推理繁忙时让出。旧成绩及费用全部保留；跨时段配对存在GPU争用变化，不能单独作为采样算法因果收益证据，需稳定条件下新鲜确认。见[资源记录](../artifacts/inference_resource_policy_amendment_round155_20261016.json)。','']
    for arm,row in study['summaries']['all89']['arms'].items():lines.append(f"| {labels[arm]} | {row['scored']}/89 | {row['successes']} |")
    lines+=['','只比较双方均有有效成绩的同题配对。所有中途统计均为探索性观察，最终看全量；bootstrap区间没有多重比较校正。','',
        '| 比较 | 配对题数 | 左/右成功数 | 胜/负 | 净差 | 95%区间 | 双侧精确p |','|---|---:|---:|---:|---:|---|---:|']
    for key,row in comparisons.items():
        left,right=key.split('_vs_');interval=row['task_bootstrap_gain_95_interval'];gain=row['paired_gain_fraction']
        ci=f'{interval[0]*100:.1f}至{interval[1]*100:.1f}个百分点' if interval else '无区间'
        net=f'{gain*100:+.1f}个百分点' if gain is not None else '未配齐'
        lines.append(f"| {labels[left]} / {labels[right]} | {row['pairs']} | {row['left_successes']}/{row['right_successes']} | {row['wins']}/{row['losses']} | {net} | {ci} | {row['exact_McNemar_two_sided_p']:.4g} |")
    rows=[r for r in study['records'] if r['official_valid'] and r['arm']=='process_value'];steps=sum(r['steps'] for r in rows);changed=sum(r['changed_token_choices'] for r in rows)
    local=study['summaries']['local']['comparisons']
    lines+=['','本地独立配对结果（只用127.0.0.1:18610）：','',
        '| 比较 | 配对题数 | 左/右成功数 | 胜/负 |','|---|---:|---:|---:|']
    for key,row in local.items():
        left,right=key.split('_vs_')
        lines.append(f"| {labels[left]} / {labels[right]} | {row['pairs']} | {row['left_successes']}/{row['right_successes']} | {row['wins']}/{row['losses']} |")
    local_rows=[r for r in rows if '127.0.0.1' in r['endpoint']]
    lines+=['',f"本地已评分引导组{len(local_rows)}次，干预点{sum(r['steps'] for r in local_rows)}个，相同uniform下实际改变token {sum(r['changed_token_choices'] for r in local_rows)}次。单题成功且未发生value改变抽样，不能当作干预起效的证据；同seed的独立环境也不保证逐token一致。",'']
    lines+=['',f'已完成引导组保留 {steps} 个决策点；相同uniform下相对零强度分布实际改变token的有 {changed} 次。这是机制统计，不是同状态未来价值的真值。']
    audit_path=ART/'prefix_value_mechanism_audit_round128_20261016.json'
    if audit_path.exists():
        a=json.loads(audit_path.read_text());lines.append(f"实际RPC/已发表回复token审计：已检查 {a['trials_checked']} 次过程运行，一致={a['all_checked_consistent']}；未发表的中断回复步骤在JSON单独披露。")
    costs=study['costs'];paused_path=ART/'prefix_value_paused_endpoints_round129_20261016.json';paused=json.loads(paused_path.read_text()) if paused_path.exists() else {}
    lines+=['',f"费用下界：已知输入 {costs['known_input_tokens']:,} tokens、输出 {costs['known_output_tokens']:,} tokens；{costs['unknown_final_usage_requests']} 次请求最终用量未知。包含当前已结束单元及保留的 {len(study['infrastructure_attempts'])} 次基础设施尝试，不含活跃请求和独立诊断；输入含缓存，不能视为GPU秒。",'',
        '147端点：'+('暂停新派发：'+str(next(iter(paused.values())).get('reason','')) if paused else '当前未暂停。')+' 已通过DLC认证终端解决远端访问。','',
        '局限：V为未经监督校准的自评代理；稀疏top8会截断支持集，原生组用于检验整个改造的净效果。该基准已有历史暴露，最初3题单列开发集，其余86题单列扩展集；原生补充组在首个开发成绩后登记。', '',
        '独立value诊断：完整138例历史前缀中，同题不同未来结果的14对只排对6对。原指定token查询中断时保留99/138例，其按任务隔离的部分分析AUC=0.4915、排对4/9；没有部署到主实验，不能作为完整诊断或在线改进证据。','',
        '147故障定位：用户提供的堆栈与原服务commit的CPU复现一致，指定token查询与普通请求合批时，旧prefill函数没有处理可选的None列表而调用torch.tensor(None)。实际失败批次未保留。原267份配置均关闭native指定token查询；主采样规则不变。补丁已写入旧远端容器并通过CPU回归；新运行进程是否加载仍以activation记录为准。证据：[故障复现](../artifacts/sglang_prefill_none_round133_20261016/cpu_regression.json)。','',
        '证据：[实时统计及逐题记录](../artifacts/prefix_value_study_round128_20261016.json)、[实际接口审计](../artifacts/prefix_value_mechanism_audit_round128_20261016.json)、[完整协议与历史记录](agent_sampling_pass4_design_20260929.md)。','']
    activation_path=ART/'remote147_patch_activation_round134_20261016.json'
    if activation_path.exists():
        activation=json.loads(activation_path.read_text());lines+=['',f"远端补丁激活阶段：{activation['phase']}；作业{activation['new_job']}申请原资源配额的8张卡，启动闸门等待原节点{activation['node']}和147 IP核实。旧作业于08:44 UTC被外部停止，2次未评分网络中断的消耗已保留并登记原配置补跑。运行进程是否已加载以activation JSON的runtime_patch_loaded为准。",'']
    head_path=ART/'learned_prefix_value_features_prefill_round133_20261016/crossfit_analysis.json'
    if head_path.exists():
        head=json.loads(head_path.read_text());metrics=head['comparisons']['learned_value'];ranking=metrics['within_task']
        lines+=[f"完整138例监督读出：AUC={metrics['AUC']:.4f}、Brier={metrics['Brier']:.4f}；同题不同未来结果排对{ranking['correct']}/{ranking['mixed_pairs']}。这是完整旧前缀集的离线结果，未用于改变当前267次采样。",'']
    dense_path=ART/'dense_prefix_value_round135_20261016/state.json'
    if dense_path.exists():
        dense=json.loads(dense_path.read_text());lines+=[f"扩展过程价值训练集：固定历史native轨迹的turn0/2/5/10/20、offset64/256/1024，当前{dense['completed']}/{dense['planned']}，阶段{dense['phase']}。加入短回复覆盖的修订在任何compiled采集前登记。按整题隔离训练、同轨迹加权，校准只用训练任务的内层留出预测；相关前缀不当作独立结果。",'']
        analysis_path=dense_path.parent/'crossfit_analysis.json'
        if analysis_path.exists():
            dense_analysis=json.loads(analysis_path.read_text());m=dense_analysis['comparisons']['learned_value'];rank=m['matched_positions']
            lines+=[f"扩展集监督读出：按轨迹加权AUC={m['AUC']:.4f}、Brier={m['Brier']:.4f}；同任务/turn/offset配对{rank['matched_prefix_pairs']}个，覆盖{rank['tasks']}题，任务宏平均排序正确率={rank['macro_task_accuracy']}。尚未构成在线收益证据。",'']
    prefill_dense_path=ART/'dense_prefix_value_prefill_round135_20261016/state.json'
    if prefill_dense_path.exists():
        dense=json.loads(prefill_dense_path.read_text());lines+=[f"较早409前缀集的teacher-forced采集，当前{dense['completed']}/{dense['planned']}，阶段{dense['phase']}。外部停机造成中断，保留所有已知费用和未知请求；不与新版1189集混合，不将部分采集称为完整诊断。",'']
        analysis_path=prefill_dense_path.parent/'crossfit_analysis.json'
        if analysis_path.exists():
            a=json.loads(analysis_path.read_text());m=a['comparisons']['learned_value'];rank=m['matched_positions']
            lines+=[f"扩展prefill集监督读出：AUC={m['AUC']:.4f}、Brier={m['Brier']:.4f}，同进度配对任务宏平均排序正确率={rank['macro_task_accuracy']}；完整逐题结果在crossfit_analysis.json。",'']
    pipeline_path=ART/'learned_prefix_pipeline_round136_20261016.json'
    if pipeline_path.exists():
        pipeline=json.loads(pipeline_path.read_text())
        if pipeline['phase'].startswith('superseded'):
            lines+=['旧监督value自动部署流程已由本地完整诊断替代；24次任务未启动，当前不再自动部署这版读出。','']
        else:lines+=[f"监督value流水线：{pipeline['phase']}。原计划24次训练外任务另记round136；是否部署必须看完整价值诊断，当前阶段不代表实际收益。",'']
    learned_path=ART/'dense_prefix_value_bias_round141_20261016/deployment_screen.json'
    if learned_path.exists():
        d=json.loads(learned_path.read_text());lines+=[f"本地价值读出已完成{d['rows']}前缀/{d['trajectories']}轨迹/{d['tasks']}题，留出Brier={d['held_out_Brier']:.4f}，先验={d['prior_Brier']:.4f}；同题同位置任务宏平均排序={d['macro_task_ranking_accuracy']:.4f}。决定：{d['decision']}，旧24次自动部署已撤销，原任务验证继续。",'']
    for tag,label in [('qwen35_full_support_pilot_round139_20261016','全支持自评value'),('qwen35_context_contrast_pilot_round146_20261016','全支持上下文密度比')]:
        path=ART/('tb21_analysis_'+tag+'.json')
        if path.exists():
            d=json.loads(path.read_text());lines+=[f"独立{label}试验：有效{d['valid']}/{d['planned']}，成绩/清理完整={d['complete']}，费用完整={d['complete_cost_accounting']}；配对={d['comparisons']}。采样器和成绩独立于原267记录。",'']
    full_path=ART/'full_context_value_fidelity_round143_20261016/analysis.json'
    if full_path.exists():
        d=json.loads(full_path.read_text());f=d['comparisons']['full_value'];c=d['comparisons']['compact_value']
        lines+=[f"完整原生上下文自评：固定{d['rows']}例，完整上下文Brier={f['Brier']:.4f}、同题成败排序{f['correct']}/{f['mixed_pairs']}；同期compact={c['Brier']:.4f}、{c['correct']}/{c['mixed_pairs']}。历史请求长度138/138核对通过；仍非同状态反事实Q真值，不据此部署。",'']
    structured_path=ART/'tb21_analysis_qwen35_structured_action_pilot_round153_20261016.json'
    if structured_path.exists():
        d=json.loads(structured_path.read_text());c=d['comparison']
        lines+=[f"自然思考后动作语法采样：有效{d['valid']}/{d['planned']}，成对{c['pairs']}，方法/原生成功{c['method_successes']}/{c['native_successes']}，胜/负{c['wins']}/{c['losses']}。单回复80k和原任务时限保留；完整任务效果尚未充分验证，首对还涉及资源条件变化。",'']
    temporary=REPORT.with_suffix('.tmp');temporary.write_text('\n'.join(lines));temporary.replace(REPORT)

if __name__=='__main__':render(json.loads((ART/'prefix_value_study_round128_20261016.json').read_text()))
