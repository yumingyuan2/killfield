# Katarun 长期专项（自有路线，不动 G2）

用户授权：不限时长、全部本机算力；G2 属于 GPT 的独立工作，不改其文件/模型/输出。

## 目标

真实的 ≥90% 胜率，对 Infinity、Hybrid、Anchor V3、Hybrid Night2（全部换边，双杀与超时留在
分母）。当前最佳仍是 v2e Infinity：Anchor 81.5% (130局)、Night2 79.2% (130局)、
Hybrid 93.3% (60局)、原版 Infinity 自对弈 29.2% (7-3-14 /24)。

## 现有自有资产

- `engine/src/infinity/*` 的风险概率校准（v2e，权重 min(3.5*prior,1)，去掉 0.38 地板）；
- `viewer/kf_infinity.wasm` 6b4b937c…（v2e + kf_clone），`challenge/v2e.wasm` 是纯 v2e；
- `kf_clone` 深拷贝 handle（`engine/src/wasm.rs`），克隆态 render 与 hybrid obs 一致；
- `tools/infinity-beam.mjs`（根 beam，线性 critic 叶值，失败）；
- `tools/infinity-rollout.mjs`（topK v2e 候选 + 精确对手 argmax + linear critic 重排/rollout，
  一步重排 38.3%、rolloutH8 65%，都差于 v2e 78.3%）；
- critic 数据 `outputs/infinity/challenge/value-data`（150 局，37,784 状态）；
- 训练好的状态值 critic（AUC 0.842 HybridPath / 0.855 linear），以及 `tools/train_infinity_value.py`。

## 长期计划（迭代，允许跑数小时）

### Phase 1 — 动作条件 Q 数据（反事实）
1. 用 v2e 对 Night2/Anchor 打真实对局，在抽样的本方决策帧上（如每 4–8 帧）枚举合法动作 a；
2. 对每个 a：`kf_clone` → 施加 a 与对手真实 HybridPolicy argmax 动作 b → `kf_step`；
3. 延续（继续我方策略 vs 精确对手）到终局，或到截断点用状态 critic 自举；
   记录该 (state,a) 的 Monte-Carlo 回报 y ∈ {+1,-1,0}；
4. 保存 `obs(1028) + mask(10) + a(18 one-hot) + y`。并行 16–28 worker，断点续跑。
5. 先测短 roll-out 预算下的标签噪声/吞吐（500 状态 × 18 动作为一个小批次），
   再决定是否投入数小时拉长 roll-out。

### Phase 2 — 训练动作级 Q
- 结构候选：obs → shared trunk（可复用 anchor 的 feature trunk 或独立 MLP）→ 18 个 Q 头，
  或 Q(s,a) 拼接 one-hot a 的 MLP。损失用 Huber 对 y（另加二分类 win 概率辅助）。
- 验证：留出对局上逐状态 argmax Q 的动作与 v2e 选择的胜率/一致率，
  以及“Q 排序选动作”在短评测集上的真实胜率。
- 只有离线数据过关后才接入在线搜索。

### Phase 3 — clone-MCTS / PUCT
- 节点 = 克隆 handle 或 (board 快照 + kf_clone)，同时动作；对手用精确 policy 或学习到的 reply head。
- 根 prior 可用 v2e 记录 / Q 模型；访问分布作策略目标；叶值用 Q 或价值 critic。
- 先做根 PUCT + 少量仿真，验证能改写决策且强于 v2e，再扩规模。
- 关键：之前 beam 在浅层不开火、强制开火会自杀，需要 Q 能评价“开火后数帧”的回报，
  而不是靠静态状态值。

### Phase 4 — 评测与交付
- 同 seed 换边、60–130 局级对照；保留历史数据；未达 90% 不宣称达标。
- 若要交付浏览器审阅入口，加独立控制器/独立资产，不动 G2。

## 不变量
- 不修改 `outputs/infinity/g2/*`、`tools/infinity-g2-*`、`train-infinity-g2.py`、G2 模型/日志。
- 不以重启 G2 来借力；可以用公共引擎/物理学 API 与自己的工具。
- 所有报告标明超时/双杀不计胜。
