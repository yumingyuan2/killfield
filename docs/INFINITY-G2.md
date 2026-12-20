# Infinity G2 实验记录

[观战 G2 对 Hybrid Night2](http://127.0.0.1:8018/?left=infinity_g2&right=hybrid_night2&lang=zh&vision=1) · [对 Anchor V3](http://127.0.0.1:8018/?left=infinity_g2&right=anchor_v3&lang=zh) · [G1 对 G2](http://127.0.0.1:8018/?left=infinity_guide&right=infinity_g2&lang=zh&vision=1) · [亲自挑战 G2](http://127.0.0.1:8018/?opponent=infinity_g2&lang=zh)

在项目目录运行 `Infinity.cmd`，或者沿用已经开着的本地网页。旧标签页保留原选手，刷新后可选 Infinity G2。按 T 切换战术透视，按英文句点单步。PUCT 后的数字表示本帧完成的模拟次数和到达的最深层数。V 综合网络的胜负估计和树回传值，24 帧阵亡风险对应接下来约 0.96 秒。G1、G2、手写版都保留。G2 只用于非排位。

## 冻结的训练版本

- 检查点为 `outputs/infinity/g2/infinity_guide_v2.pt`，部署权重为 `viewer/assets/infinity_guide_v2.bin`。SHA-256 为 `066013146d97688cc59abde3399ef1e110e4bff9c0fdef0f370e4070af774777`。模型清单记录训练样本、物理模拟器哈希和 PyTorch 对照输出。
- RTX 5060 Laptop GPU 上一次两阶段训练。第一阶段 18 轮，取第 12 轮作为自博弈教师。收集树搜索样本后继续 20 轮，保存验证损失最低的第 9 轮。训练和验证按地图种子分组，双方和整局轨迹归入同一组。未按对战胜率筛选版本，完成即发布。
- 共 20,480 局，2,543,273 帧含结算，1,903,024 条双方视角的有效决策。训练 1,706,152 条，验证 196,872 条，验证涉及 2,074 张地图。离线从提交动作前的公开状态重建特征，后续事件只作标签。每场重新建局，局内统计不跨局。
- 分布偏向近战。每六张图中五张取初始中心距至多 2.25 格且中心射线可见的真实开局，一张不过滤。没有移动出生点、事后择胜或混进实测录像。此分布下的验证表现不能直接换算为随机地图胜率。

| 采集阶段 | 局数 | 有效决策 | 小于 1 格 | 小于 1.65 格 | 双杀 | 超时 |
|---|---:|---:|---:|---:|---:|---:|
| G1 引导的探索 A | 4,096 | 367,848 | 53,348 | 201,552 | 960 | 33 |
| G1 引导的探索 B | 8,192 | 711,558 | 102,568 | 395,536 | 1,941 | 48 |
| 双方均用中间网络和 PUCT | 8,192 | 823,618 | 112,274 | 458,094 | 2,058 | 6 |

## 奖励、动作与观测

采用多任务监督训练和访问分布蒸馏。终局回报从当前观察方计算，胜 +1、负 −1、双杀 0、超时 0。四类终局分别做分类，实际执行的动作 Q 回归上述回报。无中间奖励和击中塑形，未用 PPO。提前开火、危险、逃生和移动等信号是辅助标签、特征或搜索启发。训练时未来 8、24 帧阵亡分别标记双方在第 t+1 至 t+8、t+24 帧内的真实死亡。未来 3 帧开火从当前动作起含本帧，只计实际发射，排除结算期。

每帧 18 个按键组合，编号 `6 × 行进 + 2 × 转向 + 开火`。行进 0 后退、1 静止、2 前进。转向 0 左、1 保持、2 右。开火 0 松开、1 按下。主动转向每帧最多 10°，五发在场上限和松开扳机规则由物理引擎执行。不能开火时去掉等效的开火动作。

神经网络输入 239 个 float32。以下标从零开始，距离以格为单位，u(x) = x / (1 + |x|)。编码器见 [G1 公共特征](../viewer/src/infinity-guide.js)、[G2 拼接](../viewer/src/infinity-g2-physics.js) 和 [物理探测](../engine/src/infinity/rollout.rs)。

| 下标 | 内容 |
|---|---|
| 0–17 | 宽/12、高/10、min(1,局内帧/750)、在场弹数/10、u(静止帧/10)、对手上帧两轴位移各除以 0.08、转角变化/10、九种移动的先验和开火先验 |
| 18–53 | 先己后敌，各 18 维。x/宽、y/高、sin(朝向)、−cos(朝向)、剩余弹数/5、可开火标志、两轴小数部分、从正上方顺时针每 45° 八条射线再加车头和车尾的 1/(1+到墙距离) |
| 54–62 | u(对手横向偏移)、u(纵向偏移)、中心距/15、1/(1+中心距)、各自指向另一方的角差的正弦和余弦、中心射线是否可见 |
| 63–202 | 最多十发弹，按到己方距离升序，每发 14 维，不足补零。归属（己 −1 敌 +1）、寿命/250、已反弹、新建、相对己方和敌方的两轴位置分别经 u 变换、两轴帧速度/0.09、分别对己方和敌方的直线最近时间及最近距离特征 |
| 203–211、221–229 | 先己后敌，各 9 个移动在现有弹道下连续执行 8 帧。第 k 帧首次遇险填 (k−1)/8，全部安全填 1 |
| 212–220、230–238 | 先己后敌，各 9 个移动执行一步后开火，固定双方后续位置，探测 12 帧。第 k 帧命中对方填 1−(k−1)/16，回弹先撞自己填 −1，无法开火或未命中填 0 |

子弹对每辆车的最近时间 t = −(相对位置·速度)/max(10⁻⁹,速度平方)，时间特征 u(t/12)。用 t 限制到 [0,min(24,剩余寿命)] 的位置求最近距离 d，输入 1/(1+4d)。完整墙图由模拟器直接使用。敌方扳机状态根据可见发射推断，观察不包含对手本帧未提交的输入、身份、种子或未来位置。

## 学习与树搜索

网络为 239 → 160 → 112 → 80 → 64 的全连接网络，隐藏层使用 ReLU，训练时 dropout 0.09。共 70,656 个参数。输出按顺序是己方和对方各 18 个动作、4 类终局、双方 8 帧和 24 帧阵亡、双方 3 帧开火、己方 18 个 Q。AdamW 批量 4,096，权重衰减 0.01，两阶段学习率分别从 0.0024、0.0012 余弦下降到 0.0001。

[训练实现](../tools/train-infinity-g2.py) 中每条样本损失为

```text
w × CE(己方策略) + 0.65 × CE(对手实际动作)
+ (1 + 0.55 × I[距离<1]) × (
  0.9 × CE(终局) + 2 × mean BCE(双方两档风险)
  + 0.65 × mean BCE(双方开火) + 0.4 × (tanh(Q实际动作) − 终局回报)²
)
```

有树搜索时策略目标为 85% 根访问分布加 15% 教师动作。教师为当前物理搜索首选，无物理扩展时取访问最多的动作。无树搜索时有物理标签用首选，缺少标签用实际动作。w 初值在树样本、物理标签、无标签三种情况下分别为 1.65、1、0.22，再乘以下三项。

- 1 + 0.55 × 胜局指示 − 0.35 × 己方 8 帧阵亡指示
- 1 + 0.65 × 距离小于 1 格指示 + 0.30 × 距离小于 1.65 格指示
- 1 + 0.65 × 目标分布的开火概率

[搜索实现](../viewer/src/infinity-g2.js) 为同时行动的双边 PUCT。两侧各自按 Q 和先验独立选择，按联合动作展开。双方共享一个局面，按相反符号回传。探索系数 1.65，逐层折扣 0.985。每个非终局新叶都执行网络，估值为 0.78 × (胜率−负率) + 0.14 × (敌−己 24 帧死亡概率) + 0.08 × (敌−己 8 帧死亡概率)。树中首次命中即停止，用幸存者 8 帧逃生特征折减击杀价值。正式比赛和训练标签继续执行真实结算，保留延迟双杀。

- [自博弈](../tools/infinity-g2-train-tree.mjs) 在根混入 14% 随机探索先验，中心距小于 1.2、小于 2.25、其余分别模拟 24、16、6 次。每方每三次决策有一次叠加深度 12、束宽 1 的物理复核。实战关闭随机探索。
- 网页单方每帧最多分给神经树 9 ms，双 Infinity 时每方最多 4 ms，包含在 40 ms 内。中心距小于 1.65、小于 3、其余分别最多模拟 48、24、8 次。每层依次执行 1、2、2、3、3、3、3 帧，最多 7 层、17 帧。首次按下后续松开。神经树没有全图穷举，另由物理束搜索看较长弹道。
- 树策略、危险和价值共同调整物理搜索的对手先验与四项评分。浏览器和离线固定深度对战可在完整搜索的可生存候选里进一步改选，限于原分差 1.25 以内。截止前没有完成整层则用本帧部分安全结果或保底动作。原生接口只返回一个候选，因此只应用搜索前的先验与评分调整。离线原生深搜使用 128 次模拟。

验证集小于一格时，己方 8 帧死亡 Brier 为 0.06818，3 帧开火为 0.11498。常数频率预测分别为 0.16451 和 0.21757，越低越好。开火预测衡量能否预见实际发射，不直接表示开火是否有利。

## 对局与失误

| 评测 | G2 胜 | 负 | 双杀 | 超时 | G2 胜率 | 同图 G1 |
|---|---:|---:|---:|---:|---:|---:|
| 纯网页 Anchor V3，200 图 | 282 | 98 | 19 | 1 | 70.50% | 304/400，76.00% |
| 纯网页 Hybrid Night2，50 图 | 74 | 19 | 6 | 1 | 74.00% | 70/100，70.00% |
| 固定深度 Hybrid Night2，150 图 | 231 | 54 | 14 | 1 | 77.00% | 238/300，79.33% |
| 固定深度 Anchor V3，50 图 | 70 | 26 | 4 | 0 | 70.00% | 79/100，79.00% |
| 固定深度 Laika，50 图 | 100 | 0 | 0 | 0 | 100.00% | 100/100，100.00% |

Anchor V3 的正式判定只用 400 局纯网页结果。两代都用 8 个 Chrome 标签页，每个标签页独立以 25 Hz 运转。G2 左右各赢 131 和 151 局，实际 24.991 Hz。9,385 次决策在截止前没拿到完整的一层，其中 359 次使用本帧保底动作。共 98,394 帧，未请求原生计算，独立重放和对手动作复核均通过。89,523 次决策里有 10.48% 没完成整层。对手有 119 帧在截止时刻之后才算完，仍按原动作计入。G1 在之前的独立批次只有 7/94,294 次未完成整层。两代浏览器版本、对手权重、物理引擎与种子相同，但实际运算负载有差异。配对胜率差为 −5.50 个百分点，按地图计算的近似 95% 区间为 −11.35 至 +0.35 个百分点。G2 达到 60% 目标，本轮落后于 G1。

Night2 的两代网页对照各开 4 个标签页。G1 同时在生成自博弈，G2 同时在进行固定深度对战。G1 以 24.994 Hz 完成 25,388 帧，23,116 次决策中 292 次未完成整层。G2 以 24.995 Hz 完成 28,350 帧，26,455 次决策中 220 次未完成整层，4 次完全依靠保底。G2 实际完成 300,412 次树模拟，新展开 297,770 个联合动作节点，最深 7 层。15 局从负变胜，9 局从胜变负。按地图配对，胜率差的近似 95% 区间为 −7.5 至 +15.5 个百分点。机器负载不同，不能将这 4 个百分点归因于新网络。

固定深度对照都使用深度 96、束宽 3。两代物理搜索设置相同，G2 还多做神经树搜索，不限时。Night2 胜率差为 −2.33 个百分点，按地图配对的近似 95% 区间为 −8.44 至 +3.77 个百分点。空弹帧从 2,018 增至 3,756，双杀从 6 增至 14。Laika 的 100 局录像全部用原始排位引擎再现，共 15,105 帧，录像复核不增加对战样本。

### 近身博弈

按双方仍存活时的中心距小于一格计算。提前开火只计首次进入一格之前 12 帧内的实际发射。静止按位置连续至少 3 帧变化极小统计。风险误差在两代同一批录像的每个相同局面分别推理，按是否在接下来 24 帧内阵亡计算 Brier 分数，越小越好。它衡量原轨迹上的预测误差，无法推断另一种行动的结果。

| 网页场次 | 进入一格的局数 | 提前开火局数 | 一格内静止帧 | 一格内空弹帧 | 败局中一格内中弹 | 同批局面风险误差 |
|---|---:|---:|---:|---:|---:|---:|
| Night2，G1 | 91 | 28 | 370/3341 | 292/3341 | 17/23 | 0.0628 |
| Night2，G2 | 94 | 34 | 537/3582 | 355/3582 | 16/19 | 0.1326 |
| Anchor V3，G1 | 364 | 129 | 978/10,769 | 1,067/10,769 | 62/74 | 0.0769 |
| Anchor V3，G2 | 359 | 121 | 1,063/11,270 | 1,741/11,270 | 77/98 | 0.1751 |

同一批 Night2 的 6,923 个近身局面中，实际 24 帧阵亡率为 10.17%，G1 平均预测 8.92%，G2 平均预测 30.43%。Anchor V3 的 22,039 个近身局面中，实际为 12.54%，G1 预测 12.35%，G2 预测 37.84%。G2 还把接下来 3 帧的开火概率估到 40.76%，实际发射率只有 12.80%。G2 的问题包括高估危险和开火频率。针对下一轮，建议把更多完整物理搜索下的常规开局、贴身后撤、主动留弹与可安全穿越的反弹局面纳入独立自博弈。对局测试图应继续保留作评测。

### 同图同座录像

以下每一对来自 Night2 网页计时赛，同图、同为右方。四条录像都没有触发超时保底。

- 地图 9200005 的 [G2 胜局](http://127.0.0.1:8018/?exhibition=g2-night-win&lang=zh&vision=1) 与 [G1 败局](http://127.0.0.1:8018/?exhibition=g1-night-loss&lang=zh&vision=1)。G2 在第 23 帧开出唯一一炮。第 31 帧 Night2 被自己的反弹弹击毁。G1 在同图第 198 帧中弹。两代实测各有 4 场由 Night2 自伤而获胜。
- 地图 9200049 的 [G2 败局](http://127.0.0.1:8018/?exhibition=g2-night-loss&lang=zh&vision=1) 与 [G1 胜局](http://127.0.0.1:8018/?exhibition=g1-night-win&lang=zh&vision=1)。G2 首次近身前已开火，49 个近身帧里有 44 帧空弹，第 264 帧中弹。G1 有 19 个近身帧，只有 2 帧空弹。

### 只改一个动作的对照

固定深度测试地图 5800012 右方的 [G2 原局](http://127.0.0.1:8018/?exhibition=g2-close-loss&lang=zh&vision=1) 和 [第 24 帧改直行](http://127.0.0.1:8018/?exhibition=g2-close-branch&lang=zh&vision=1) 可单步对照。前 23 帧双方输入完全相同，第 24 帧对方输入也相同。此时距离 0.927 格，G2 尚有 4 发可用，模拟 48 次，估计 8 帧阵亡风险 5.2%，24 帧风险 19.4%。将动作 16（前进右转、松开扳机）替换为纯物理搜索选出的 14（直行、松开扳机），以后双方从新局面重新决策。原局第 38 帧被击毁，替换后第 189 帧 Night2 被自己的反弹弹击毁，G2 获胜。单独改动第 27 或第 38 帧都没有改变原局败果。该分支用于定位一个具体判断失误，不能算作新版本战绩。

## 复现与检查

以下命令从项目目录执行。自博弈工具可断点续跑，输出目录固定在 `outputs/infinity/g2`，重训前保存该目录及网页权重。编码缓存位于系统临时目录的 `killfield-g2-samples`。初始化阶段和续训阶段的 PyTorch 种子分别为 267011、267012。GPU 计算不保证逐位重复。重新发布会替换 G2 的三个资源，保留 G1 与两个原引擎。

```powershell
$d = "outputs/infinity/g2"
node tools/infinity-build.mjs --g2 --staging
node tools/infinity-g2-check.mjs "$d/tree.wasm"
node tools/infinity-g2-selfplay.mjs --seed 8000000 --dir "$d/bootstrap" --games 4096 --threads 16
node tools/infinity-g2-selfplay.mjs --seed 8100000 --dir "$d/diverse" --games 8192 --threads 16
node tools/infinity-g2-data.mjs bootstrap
node tools/infinity-g2-data.mjs diverse
python tools/train-infinity-g2.py bootstrap
node tools/infinity-g2-selfplay.mjs --seed 8300000 --dir "$d/treeplay" --games 8192 --threads 18 --tree
node tools/infinity-g2-data.mjs treeplay
python tools/train-infinity-g2.py finish
node tools/infinity-g2-publish.mjs
node --test viewer/tests/infinity*.test.mjs
python tools/infinity-g2-smoke.py --port 8018
```

发布前核对模拟器和权重哈希及 64 个输出的导出一致性。此次 JS 和 PyTorch 最大绝对差为 0.00000143。独立随机动作测试在 100 张图上检查了 4,272 个双方视角的单步模拟状态，覆盖 99 次首次命中。运行中的桌面网页只跟随已发布的资源，临时训练文件不会重新加载网页。

### 本轮实际评测命令

以下仅作复现记录。Laika 的报告分母固定为 100 局。所有比赛双方换边，双杀与超时记入分母。实测 500 个地图种子均与 20,480 个自博弈种子分离。两代对照使用相同的地图和座位。

```powershell
$d = "outputs/infinity/g2"
python tools/infinity-chrome.py --guide --tabs 4 --opponent hybrid_night2 --seed 9200000 --maps 50 --dir "$d/night-g1" --resume
python tools/infinity-chrome.py --g2 --tabs 4 --opponent hybrid_night2 --seed 9200000 --maps 50 --dir "$d/night-g2" --resume
python tools/infinity-chrome.py --formal --g2 --tabs 8 --opponent anchor_v3 --seed 861901 --dir "$d/anchor-g2" --resume
node tools/infinity-arena.mjs --g2 --depth 96 --width 3 --threads 9 --maps 50 --opponent laika --seed 6000000 --record --dir "$d/laika"
node tools/infinity-arena.mjs --g2 --depth 96 --width 3 --threads 10 --maps 50 --opponent hybrid_night2 --seed 5800000 --record --dir "$d/fixed-night"
node tools/infinity-arena.mjs --g2 --depth 96 --width 3 --threads 14 --maps 100 --opponent hybrid_night2 --seed 6300000 --record --dir "$d/extra-night"
node tools/infinity-arena.mjs --g2 --depth 96 --width 3 --threads 10 --maps 50 --opponent anchor_v3 --seed 5900000 --record --dir "$d/fixed-anchor"
```

正式计时页禁用热更新。程序为每批保存浏览器、模型、代码哈希、种子与逐帧动作。历史批次的 `--resume` 只接受相同的冻结清单。网页更新后重测请用单独目录。复核使用独立的排位引擎重新播放，外部对手还会逐帧重新计算其动作。

```powershell
node tools/infinity-audit.mjs "$d/anchor-g2" --policy --threads 10
node tools/infinity-audit.mjs "$d/night-g2" --policy --threads 4
node tools/infinity-guide-review.mjs --review "$d/night-g2"
node tools/infinity-guide-review.mjs "$d/night-g1" "$d/night-g2"
node tools/infinity-guide-review.mjs outputs/infinity/guide1/formal-anchor "$d/anchor-g2"
node tools/infinity-g2-compare.mjs "$d/night-g1" "$d/night-g2" "$d/night-web-paired"
node tools/infinity-g2-compare.mjs outputs/infinity/guide1/formal-anchor "$d/anchor-g2" "$d/anchor-paired"
node tools/infinity-guide-review.mjs --explain "$d/fixed-night/5800012-1.json"
node tools/infinity-guide-review.mjs --branch "$d/fixed-night/5800012-1.json" 24 "$d/branch-24.json"
```

桌面原生模式可用 [本机 G2 对 Night2](http://127.0.0.1:8018/?left=infinity_g2&right=hybrid_night2&lang=zh&engine=native&vision=1)。若原生服务不可用或连续三次错过截止时间，会自动切回网页。离线深搜单局试验使用下面的命令。地图 5800012 右方在第 74 帧首次中弹，结算后负。该场不计入任何批次。

```powershell
node tools/infinity-host.mjs deep --g2 --threads 4 --maps 1 --seat 1 --depth 192 --width 12 --opponent hybrid_night2 --seed 5800012 --dir "$d/deep"
```
