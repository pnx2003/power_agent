 Phase 1：offline trajectory power experiment。
我正在研究将以下两类方法应用到 long-horizon terminal agents：
1. Reasoning with Sampling / Power Sampling：
核心思想是从 base model 的 sequence-level powered distribution p(x)^alpha 中采样，而不是简单 token-level lowering temperature。
2. Policy-Only Power Sampling for closed-loop control：
对交互轨迹只 power agent policy，不 power environment transition。
我们的目标 benchmark 固定为：
terminal-bench/terminal-bench-2-1
而且我觉得 Terminal-Bench 2.1 很适合先做这条线。它有 89 个任务，2.1 是对 2.0 的修订版；官方通过 Harbor 运行，也支持 custom agent。更关键的是，Harbor 的 Terminus-2 天然记录每轮 completion token IDs 和 logprobs，这正好解决我们做 Power Sampling 最麻烦的 likelihood 获取问题。(TERMINAL-BENCH)。我们已经有了terminalbench baseline的实验在/cpfs01/pnx/terminal-bench-2-1。注意我们在运行terminal bench的时候也设置了一些镜像，可以参考/cpfs01/pnx/terminal-bench-2-1/scripts/run_trajectory_iid5_full89_fast.sh（因为我们采用的是AgentBay的环境和docker不一样所以你可以参考我本地的这个目录）
Offline Policy-Only Trajectory Power Reweighting
同一个 task 独立跑 K 条真实 Agent trajectory。每条 trajectory 都实际执行 terminal，因此 observation 完全真实。Base trajectory distribution 是
Q(τ)=∏tπθ(at∣ht)PE(ot+1∣ht,at).
我们想要的 policy-only power target：
Pα(τ)∝∏tπθ(at∣ht)αPE(ot+1∣ht,at).
因为 proposal 就是原始 Agent，所以 importance weight 正好是：
w(τ)=Pα(τ)Q(τ)∝exp⁡[(α−1)∑tlog⁡πθ(at∣ht)]
环境概率直接消掉。
这意味着你甚至不用改 Terminal-Bench 的环境，就可以先验证：
Terminal Agent 的成功轨迹是否真的位于 base Agent 自己的高 likelihood 区域？
如果答案都是 No，那根本没必要花时间写 Power-SMC。如果 Yes，再做闭环版本。

---

3. 先跑最小 smoke trajectory
选择 2–3 个 Terminal-Bench 2.1 task，每个运行 2 次 Terminus-2。
验证最终结果里确实能够读取：
- task_name
- attempt_id / seed
- reward
- number_of_turns
- prompt_token_ids per turn
- completion_token_ids per turn
- logprobs per completion token
- raw or parsed assistant response
- executed terminal commands
- terminal observations
- wall-clock time
- token usage
生成一个 inspection report：
artifacts/smoke_report.md
明确写出：
- 一条 trajectory 有多少 turns
- 每个 turn 有多少 completion tokens
- logprobs 是否与 completion token 数量一一对应
- 是否存在 None / NaN / missing logprob
- Terminus-2 completion 中 analysis / plan / commands 的具体结构
现在本地serve的有qwen3.6-35b-a3b，你看可不可以获取这些，如果不行，你自己kill了看怎么在本地serve
4. 实现统一 trajectory extractor
新增独立模块，不要把实验分析散落在 Harbor 源代码里。
建议项目结构：
power_agent/
init.py
extract.py
scoring.py
reweight.py
statistics.py
plots.py
splits.py
scripts/
run_baseline.py
analyze_power.py
make_plots.py
configs/
baseline.yaml
artifacts/
...
将每一条 trajectory 提取成统一 JSONL / parquet 表。
至少保存：
task_name
attempt
reward
num_turns
total_completion_tokens
total_logprob
mean_token_logprob
per_turn_token_counts
per_turn_logprob_sum
per_turn_mean_logprob
commands
wall_time
input_tokens
output_tokens
如果可以可靠定位 completion 中 commands 对应的 token span，再额外保存：
command_token_count
command_logprob_sum
command_mean_logprob
但不要为了得到 command-only score 破坏或猜测 token alignment。
如果无法严格对齐 command tokens，就先把 full-completion score 作为 exact mechanical baseline，并在 report 中说明 command-only score 尚不可严格获得。
5. 固定开发集和测试集
Terminal-Bench 2.1 有固定 task 集。
不要根据 baseline reward 选择 easy/hard tasks。
使用 task_name 的 deterministic hash 建立固定 split：
- dev: 约 20 tasks
- test: 其余 tasks
例如：
score = SHA256("power-agent-v1:" + task_name)
按 hash 排序，固定前约 20 个为 dev，其余为 test。
把完整 split 写入：
artifacts/task_split.json
以后不能根据实验结果重新挑 task。
6. Phase-1 pilot data collection
先只运行 dev split。
每个 task：
K = 8 independent trajectories
所有 trajectory：
temperature = 1.0
因此 pilot 约为：
20 tasks × 8 trajectories = 160 trajectories
如果成本较高，可以先：
5 tasks × 4 trajectories
确认 pipeline 正确后再扩展到完整 dev split。
所有 run 必须保存原始 Harbor trial output，不要只保存聚合数字。
7. 实现 Policy-Only Trajectory Power Reweighting
基础交互轨迹分布：
Q(tau)
prod_t pi_theta(a_t | h_t)
P_E(o_{t+1} | h_t, a_t)
目标 policy-only powered distribution：
P_alpha(tau)
propto
prod_t pi_theta(a_t | h_t)^alpha
prod_t P_E(o_{t+1} | h_t, a_t)
因为 trajectories 是从 base policy Q 中采出来的，所以 importance ratio 为：
w(tau)
propto
prod_t pi_theta(a_t | h_t)^(alpha - 1)
即：
log w_i
(alpha - 1) * L_i
其中：
L_i
sum of policy completion token logprobs over trajectory i
使用 log-space + logsumexp/softmax，禁止直接 exp 大负数造成 underflow。
对每个 task 独立归一化 weights。
alpha grid 至少测试：
1.00
1.01
1.02
1.05
1.10
1.25
1.50
2.00
4.00
alpha=1 必须严格退化成 uniform weights。
8. Reward-blindness 必须严格保证
非常重要：
Power weights 只能依赖：
- model logprob
- trajectory/token/turn information
不能依赖：
- verifier reward
- test result
- pass/fail
- oracle solution
- benchmark tests
代码结构上最好让：
compute_power_weights(...)
这个函数根本不接受 reward 参数。
先计算 weights，再在独立 evaluation 模块中 join reward。
写 unit test 保证修改 reward 不会改变任何 power weight。
Verifier reward 只允许用于最后评估方法效果。
9. 三种 trajectory score
至少实现以下三个版本。
A. Full likelihood
S_full(tau)
sum_all_completion_tokens log p(token)
这是最直接、最接近原始 sequence power 的版本。
B. Mean-token score
S_mean(tau)
S_full(tau) / total_completion_tokens
这是诊断 variable-length bias 的版本。
注意：
不要声称它仍然等价于严格的 p(tau)^alpha。
把它明确命名为 length-normalized energy / heuristic power score。
C. Turn-normalized score
对于每一个 agent turn：
s_t
mean token logprob of this completion
然后：
S_turn(tau)
sum_t s_t
或者额外报告：
mean_t s_t
同样明确标注它不是原始 exact sequence likelihood，而是 Agent-specific normalized score。
如果 command token span 可以严格提取，再新增：
D. Command-only score
否则不要伪造。
10. 核心 evaluation
对于每个 task、每个 alpha：
weights_i(alpha)
softmax((alpha - 1) * score_i)
计算：
powered_expected_reward(task, alpha)
sum_i weights_i * reward_i
最终平均：
mean over tasks
同时计算 task-level bootstrap 95% CI。
bootstrap 应以 task 为 sampling unit，不要把 trajectory 当完全独立样本。
11. 必须计算 ESS
每个 task：
ESS
1 / sum_i weights_i^2
并报告：
ESS_ratio
ESS / K
输出：
alpha -> mean ESS_ratio
我特别关心：
alpha=4 是否在 long-horizon terminal trajectories 上迅速退化到 ESS≈1。
12. likelihood-success diagnostic
在具有 mixed outcome 的 task 中，即至少：
- 一条 success
- 一条 failure
计算：
P(
score(success trajectory)

score(failure trajectory)
)
等价地给出 within-task pairwise AUC / ranking accuracy。
分别针对：
- full score
- mean-token score
- turn-normalized score
- command-only score（仅在严格可获得时）
报告 bootstrap CI。
这个实验回答最基本的问题：
“Terminal Agent 的成功 trajectories 是否真的位于 base Agent 自身更高的 likelihood 区域？”
13. length bias diagnostic
必须画：
1. 
trajectory total token count
vs
full trajectory logprob
2. 
trajectory token count
vs
power weight
3. 
trajectory number of turns
vs
power weight
4. 
success/failure 的 trajectory length 分布
并计算 correlation。
重点判断：
full trajectory power 是否实际上退化成 preference for shorter trajectories。
14. horizon / prefix diagnostic
对每条 trajectory 计算：
S_1
S_1:2
S_1:4
S_1:8
...
直到 trajectory 结束
其中：
S_1:k
是前 k 个 Agent turns 的 cumulative policy score。
检查：
early-prefix likelihood 是否能够预测最终 reward。
输出：
prefix turn k
vs
success ranking accuracy / AUC
这个结果用于判断后续 online receding-horizon Power-SMC 的 planning horizon 应该设多长。
15. 最大 likelihood 和 oracle upper-bound
离线额外报告：
Uniform:
随机从 K trajectories 中选一条，对应 alpha=1。
Max-likelihood:
选择 score 最大 trajectory。
这是 alpha -> infinity 的有限样本极限。
Oracle Best-of-K:
如果 K 条里任意一条成功，则算成功。
注意：
Oracle Best-of-K 使用了 reward，只允许作为 upper bound。
绝不能把它包装成我们的 inference method。
16. Low-temperature baseline
Phase-1 pipeline 完成后，在 dev split 上实际重新运行：
temperature =
1.0
0.7
0.5
0.25
至少先每个 task 3 attempts。
比较：
Standard sampling
Low-temperature sampling
Offline trajectory power reweighting
核心问题：
trajectory-level power 的效果是否只是 lowering temperature 的结果。
不要通过已有 temperature=1 trajectories 离线伪造低温 trajectories。
low-temperature baseline 必须实际重新调用模型执行 environment。
17. 第一批必须输出的图
至少生成：
figure_1_power_vs_success.pdf/png
x = alpha
y = expected task success
lines = full / mean / turn-normalized
figure_2_alpha_vs_ess.pdf/png
x = alpha
y = ESS / K
figure_3_length_bias.pdf/png
x = trajectory token length
y = full log likelihood
marker or facet = success/failure
figure_4_likelihood_success.pdf/png
不同 score 的 success-vs-failure pairwise ranking accuracy
figure_5_prefix_predictiveness.pdf/png
x = prefix turn
y = success prediction/ranking ability
figure_6_temperature_baseline.pdf/png
standard vs low-temp vs best power configuration
不要使用 verifier 信息美化或筛掉失败 trajectory。
18. 输出主结果表
生成：
artifacts/results_summary.csv
artifacts/results_summary.md
至少包含：
method
score_type
alpha
temperature
num_tasks
trajectories_per_task
accuracy / expected reward
95% CI
mean ESS
median ESS
mean tokens
mean turns
mean wall time
19. 做一个明确的 GO / NO-GO 判断
生成：
artifacts/phase1_conclusion.md
必须根据实际结果明确回答：
Q1.
成功 trajectory 的 self-likelihood 是否高于失败 trajectory？
Q2.
strict full-sequence power 是否提高 expected task success？
Q3.
提升是否仅来自偏向短 trajectory？
Q4.
alpha 增大时 ESS collapse 有多快？
Q5.
low temperature 是否能够解释相同收益？
Q6.
early-prefix likelihood 是否预测最终 success？
最后给出：
GO:
如果 self-likelihood 与 success 有稳定正相关，且 power 在 held-out style analysis 中有潜在提升，则建议继续实现 online Power-SMC。
NO-GO:
如果成功 trajectory 并不具有更高 self-likelihood，或者收益完全由 length bias 造成，则明确说明，不要强行继续做 Power-SMC。
20. 暂时不要做的事情
当前 Phase 1 不要：
- 修改模型权重
- SFT
- RL
- 使用 verifier 搜索
- 使用 LLM judge 选 trajectory
- 实现 MCTS
- 实现复杂 Docker snapshot
- 实现完整 online SMC
- 修改 Terminal-Bench tasks
- 修改 verifier
- 修改 compute resources
- 根据 reward 重选 dev tasks
- 根据结果删除失败 trial
先把 core scientific hypothesis 验证干净。
21. Phase 2 只做设计文档，不先实现
在 Phase 1 完成后，额外写：
artifacts/phase2_online_power_smc_design.md
设计下一阶段的：
Receding-Horizon Policy-Only Power-SMC for Terminal Agents
目标流程：
current real terminal state
-> create N particle environments
-> each particle samples an Agent turn
-> execute command in its particle environment
-> observe actual terminal result
-> update policy-only importance weight
-> rollout H turns
-> compute ESS / optional resampling
-> sample/select particle using policy weights only
-> execute only the first selected action in the main environment
-> repeat
初始建议参数：
N = 8
H = 2 or 4
proposal 第一版直接用 base policy temperature=1：
q = pi
因此 incremental importance weight：
log w_t
(alpha - 1) * log pi(a_t | h_t)
这样不需要第二次 teacher-forced scoring，也不需要 environment transition probability。
同时调查 Harbor Docker environment 是否存在可靠的：
- clone
- snapshot
- checkpoint
- fork
接口。
如果不存在，不要伪装存在。
评估以下 fallback：
A. replay-based particle environment：
从 clean task environment 启动 particle，然后 replay committed command prefix。
B. Docker snapshot/commit based：
仅在能够保证需要的 filesystem/process semantics 时使用。
C. 自定义 forkable Docker backend。
明确记录各种方法对：
- filesystem state
- running processes
- tmux state
- environment variables
- random state
- network side effects
的保真程度。
不要在 Phase 1 核心假设尚未验证前投入大量时间实现它。
22. 代码质量要求
- 所有 experiment config 可复现
- 固定 random seeds
- raw trials 永不覆盖
- derived analysis 与 raw data 分开
- 每次运行保存 git commit hash
- 保存 Harbor version
- 保存 model id
- 保存 API base，但不要保存 secret key
- 不要把任何 API key 写进 repo
- unit tests 覆盖 scoring / weighting / ESS / reward blindness
- 使用 logsumexp 保证 numerical stability
- alpha=1 的 unit test 必须得到 exact uniform weights
- 缺 logprob trajectory 默认标记 invalid，不静默填 0
- errored trials 保留，不偷偷删除
23. 完成标准
不要只告诉我“代码写好了”。
完成后给我：
1. 修改/新增文件列表
2. 实际执行过的命令
3. smoke test 结果
4. model endpoint 是否真的返回 logprobs
5. trajectory schema 示例
6. 已完成实验数量
7. 核心数字
8. 所有图和表的路径
9. phase1_conclusion.md 的结论
10. 当前阻塞项
11. 如果 GO，下一步在线 Power-SMC 的具体实现建议
优先先完成：
environment check
-> 2–3 task smoke
-> extractor
-> 5 task × 4 trajectories mini-pilot
-> offline reweighting
-> ESS / length-bias analysis
确认 pipeline 正确后再扩展到 20 × 8。
这套顺序我比较推荐，因为 160 条普通 Terminal-Bench trajectory 就能先决定这个 idea 值不值得继续，而不是先花很多精力实现 Docker 分支。
还有一个我认为特别关键的潜在结果：如果你最后发现
α=4⇒ESS≈1
但
α≈1.02∼1.1
反而最好，那会形成一个很强的结论：Agent trajectory 的 power strength 不能照搬 reasoning setting；horizon 本身会放大 power dose。 下一步自然就能做 ESS-Calibrated Adaptive Power-SMC，而不是手工固定 α。这可能比单纯“Power Sampling on Terminal-Bench”更像真正的研究贡献。