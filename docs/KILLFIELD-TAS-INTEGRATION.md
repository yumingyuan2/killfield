# Killfield TAS 模型并入主 viewer（2026-12-20）

目标：把 Space `L-Shy-P/Killfield-TAS` 里**比我们原有记录多的模型，直接放进我们的
Infinity viewer**，在同一个「观看」选择器里可以和 Infinity / Infinity G1 / Infinity G2
对阵；不是另外开一个独立页面。

完整 Space 静态应用仍原样放在 `viewer/tas/`（含 TAS 编辑器、主题、回放等）。主页面
`viewer/index.html` 的 **Killfield TAS ↗** 链接可打开它；TAS 页面顶部有 **Infinity Lab**
返回链接。

## 主 viewer 新增的 17 个模型/控制器

TAS 版的 21 个控制器里，Anchor V3 / HybridNight 2 / Hybrid / Killfield / Laika 我们原有
（其中 TAS 的新版权重 Hybrid 单独以 `hybrid_tas` 加入）。新增到主「观看」选择器的是：

- **T1.0 网络** `t10`、**T0.8r2 网络** `t08r2`、**T0.5 网络** `t05`、**R2.1 网络** `r21`
- **V7.1 (9.25B)** `v71`
- **Neon 3** `neon3`、**Neon 3 激进版** `neon3agg`、**Neon 2** `neon2`、
  **Neon 1.5** `neon15`、**Neon 1** `neon1`
- **Prism 2** `prism2`、**Fable 5.2** `fable`
- **Anchor2** `anchor2`、**Hybrid (源版)** `hybrid_src`、**HybridNight** `hybridnight`、
  **Anchor** `anchor`
- TAS 新版权重 **Hybrid (TAS)** `hybrid_tas`（底层 id 是 TAS 的 `hybrid`；旧 `hybrid` 保留）

选择方法：打开主页 → Watching / 观看 → 左方选 Infinity、Infinity G1 或 Infinity G2，右方选
上面任一模型；或直接用 URL，例如：

- `http://127.0.0.1:8018/?left=infinity&right=t05&lang=zh`
- `http://127.0.0.1:8018/?left=infinity_g2&right=fable&lang=zh`
- `http://127.0.0.1:8018/?left=infinity&right=v71&lang=zh`

## 必须的桥接工作（不是原样复制）

1. **stateful 模型**（T 系、R2.1、Neon、Prism2）：用 TAS 的 `StatefulControllers` 和
   `ensurePolicyLoaded`，按席位创建实例；`viewer.js` 的 `planPolicies/tick` 在每帧调用
   `act(obs,mask,dodge)` 和 `applied(action)`。没有 stateful 实例时原行为不变。
2. **Fable 5.2**：用它的 `FableControllers` / vendored `FableBrain` 做逐帧推演；TAS
   manifest 的 document-relative `assets/...` 路径在主页面会是 404，启动时统一改成
   `tas/assets/...`。
3. **V7.1 (9.25B)**：它的规划器不在我们的 Infinity engine 里，而在自带的
   `kfv7-runtime.wasm` 中。主页面用一个**同种子、同输入动作的锁定同步影子引擎**驱动它：
   每帧先在 V7 engine 的句柄上 `kf_plan_vectors` / `kf_planned_action`，把 V7 动作写给
   主游戏，再把另一席的真实动作镜像过去并 `kf_step`。实测主/影子的 render buffer
   （438→456 floats）逐帧 **diff=0**，V7 在 `Infinity vs V7.1` 中能正常拿分。
4. **大权重分片**：GitHub 公开 fork 不允许上传新的 Git LFS 对象；T1.0/T0.8r2/T0.5 的
   `kfnet.bin` 超过 100MB，所以拆成 ≤64MiB 的 `partNNN` + `.chunks.json`，由
   `viewer/tas/src/model-bytes.js` 在三条加载路径（`r21.js`、`controllers.js`、
   `advisory-worker.js`）原样重组。所有其他模型仍走原单文件加载。
5. 原有 Infinity/G1/G2/G3 代码、原有模型、infinity 引擎均未改模型逻辑；只新增
   `viewer.js` 的 TAS 导入/驱动分支与 `infinity-view.js` 的 appliedActions 记录。

## 验证（2026-12-20，headless Chrome，8031 host）

- `/?left=infinity&right=t05&lang=zh`：加载后 8 秒到 `96 帧 · 23.5k 节点`，比分
  Infinity 1–0 T0.5，进入第 2 回合，无 pageerror。
- 逐个选择全部 16 个非 V7 新控制器对 Infinity：都有帧推进/得分，无 pageerror；
  T1.0 对 Infinity 实际跑到第 4 回合（比分 0–3）。
- `/?left=infinity&right=v71&lang=zh`：V7.1 胜出 1 回合（比分 0–1），主/影子引擎
  render 数组逐次完全相同（diff=0，frame 47→123 同步）。
- 无 V7 的 TAS 模型加载报错；旧的 14 个 Infinity viewer 测试此前通过，本次修改后需再跑
  `node --test viewer/tests/infinity*.test.mjs`。

## 仍然独立的 TAS 页面

`viewer/tas/` 是 Space 原应用（MIT，来源见 `viewer/tas/SOURCE.md` 与 `LICENSE`），
里面还有 TAS 编辑、逐帧 Play、录像/历史、主题、实时 WDL 胜率评估（T0.5/T0.8r2/T1.0），
以及它的完整 21 个控制器。它和主页面的模型集成共用同一批 `viewer/tas/assets` 与
`viewer/tas/src` 模块，但各自独立运行。主页面没有把 TAS 编辑器搬过来。
