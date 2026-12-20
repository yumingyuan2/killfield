# Infinity 系列 benchmark（3 个模型 × 6 个非 Infinity 对手）

汇总日期：2026-12-20。由 `tools/infinity-benchmark-report.mjs` 从 18 个 `summary.json` 自动汇总。
原始结果：`outputs/infinity/benchmark/v1/<model>/<opponent>/summary.json`；
聚合 JSON：`outputs/infinity/benchmark/v1/benchmark.json`。
完整矩阵于 2026-12-20 09:50:51—11:15:08（Asia/Shanghai）跑完，18 格均为 200 局。

## 测了什么

- Infinity 系列 3 个模型：`infinity`（纯搜索，v2e 代码）、`infinity_g1`（`--guide`）、`infinity_g2`（`--g2`）。
- 对手：当前 casual 菜单里的 6 个非 Infinity 控制器：Laika、Hybrid、Anchor V3、Hybrid Night2、Killfield、KataRun2 u38。
  - Killfield 是 512-ray 手写规划器，不是神经网络模型。
  - KataRun2 u38 是我此前的实验 PPO checkpoint（不是 GPT 的 G1/G2/G3）。
- 统一条件：`--depth 96 --width 3 --threads 16 --maps 100 --seed 12000000`，每图换边（各 100 局）。
- 固定工作量离线开发 arena，不是浏览器 25 Hz 实时/正式计时赛；结果只对应该协议。
- 胜率 = 胜局 / 全部 200 局；**双杀、超时不计胜但保留在分母**。

## 主表：胜率

| Infinity 模型 | Laika | Hybrid | Anchor V3 | Hybrid Night2 | Killfield | KataRun2 u38 | 合计* |
|---|---:|---:|---:|---:|---:|---:|---:|
| Infinity（纯搜索） | 100.0% | 91.5% | 75.5% | 80.0% | 99.0% | 82.0% | 88.0% |
| Infinity G1 | 100.0% | 89.5% | 74.5% | 75.5% | 100.0% | 80.5% | 86.7% |
| Infinity G2 | 100.0% | 87.5% | 67.0% | 76.5% | 100.0% | 78.5% | 84.9% |

\* 合计 = 六对手、每格 200 局，共 1200 局合并。纯搜索 1056/1200，G1 1040/1200，G2 1019/1200。

## 详细计数（胜–负–双杀–超时）

| 模型 | Laika | Hybrid | Anchor V3 | Hybrid Night2 | Killfield | KataRun2 u38 |
|---|---:|---:|---:|---:|---:|---:|
| Infinity（纯搜索） | 200-0-0-0 | 183-16-1-0 | 151-37-12-0 | 160-31-7-2 | 198-1-0-1 | 164-31-5-0 |
| Infinity G1 | 200-0-0-0 | 179-14-7-0 | 149-30-20-1 | 151-37-11-1 | 200-0-0-0 | 161-32-7-0 |
| Infinity G2 | 200-0-0-0 | 175-13-12-0 | 134-56-10-0 | 153-37-8-2 | 200-0-0-0 | 157-37-6-0 |

## 95% Wilson 区间（胜率）

| 模型 | Laika | Hybrid | Anchor V3 | Hybrid Night2 | Killfield | KataRun2 u38 |
|---|---:|---:|---:|---:|---:|---:|
| Infinity（纯搜索） | 98.1–100.0% | 86.8–94.6% | 69.1–80.9% | 73.9–85.0% | 96.4–99.7% | 76.1–86.7% |
| Infinity G1 | 98.1–100.0% | 84.5–93.0% | 68.0–80.0% | 69.1–80.9% | 98.1–100.0% | 74.5–85.4% |
| Infinity G2 | 98.1–100.0% | 82.2–91.4% | 60.2–73.1% | 70.2–81.8% | 98.1–100.0% | 72.3–83.6% |

## 按座位拆分（左/右 = 我方 seat 0 / seat 1，各 100 局）

| 模型 | Laika | Hybrid | Anchor V3 | Hybrid Night2 | Killfield | KataRun2 u38 |
|---|---:|---:|---:|---:|---:|---:|
| Infinity（纯搜索） | 100.0% / 100.0% | 94.0% / 89.0% | 77.0% / 74.0% | 79.0% / 81.0% | 99.0% / 99.0% | 82.0% / 82.0% |
| Infinity G1 | 100.0% / 100.0% | 88.0% / 91.0% | 78.0% / 71.0% | 75.0% / 76.0% | 100.0% / 100.0% | 76.0% / 85.0% |
| Infinity G2 | 100.0% / 100.0% | 88.0% / 87.0% | 72.0% / 62.0% | 76.0% / 77.0% | 100.0% / 100.0% | 80.0% / 77.0% |

## 模型哈希

| 资产 | SHA-256 |
|---|---|
| viewer/kf_infinity.wasm（base、v2e + clone） | 6b4b937c91496ade50f16053148493625c678902da677c1f7b556c172430c203 |
| viewer/assets/infinity_guide_v1.bin | be5e057323ff900e0c44866dfebe10e1b881a3d20fceea74ba51b1f80e3aadb3 |
| viewer/assets/infinity_guide_v2.bin | 066013146d97688cc59abde3399ef1e110e4bff9c0fdef0f370e4070af774777 |
| viewer/assets/infinity_g2_tree.wasm | 963640991fcb244d37d97d1fafa7af8c1270df976e922514ee9ae074f0d922dc |
| viewer/assets/anchor_v3.bin | 15d9e08949a11814598e9c72ca4efa6601ee39b72762eb73283fb2aff0993156 |
| viewer/assets/hybrid_night2.bin | de3b1d7ecec51f933db3dcaff5f6911ff6b275410bafaaeb3a06150e62dad7a0 |
| viewer/assets/hybrid.bin | 96d48cdfcd9a86e6cdcb841af5f6da173f47aa7e26a7fd167b80292a11bad83c |
| viewer/assets/challenge_u38.bin | 2684e35f365a76b5f4fb8835406d18947350d4939790d030cd743cd0ea591e10 |

对 `challenge_u38` 作为基准对手的支持只在 `tools/infinity-arena.mjs` 的 `policyFor` 白名单加了名称
（它本来就能作为 viewer casual 控制器加载）；其余测例使用原有赛制代码。G2 的模型、脚本和输出未改。

## 复现

```powershell
pwsh tools/run-infinity-benchmark.ps1 -Maps 100 -Seed 12000000 -Threads 16
node tools/infinity-benchmark-report.mjs outputs/infinity/benchmark/v1
```

驱动按 `summary.json` 存在即跳过，清空对应目录后可重测。单格命令示例（G2 对 Hybrid Night2）：

```powershell
node tools/infinity-arena.mjs --g2 --depth 96 --width 3 --threads 16 --maps 100 `
  --opponent hybrid_night2 --seed 12000000 --dir outputs/infinity/benchmark/v1/infinity_g2/hybrid_night2 --quiet
```

## 读法

- 在这套固定深度协议下，**纯搜索 Infinity 的综合胜率最高（88.0%）**，G1 86.7%，G2 84.9%；
  但相邻模型差距在单格 200 局的置信区间内多为重叠，不应过度解读名次。
- G2 的优势是与 GPT 记录一致的“带 PUCT 的先验/选招”不能直接换算成离线固定深度胜率；G2 的浏览器 25 Hz 计时结果见 `docs/INFINITY-G2.md`。
- 三款模型对 Laika 都是 200/200；最明显的差距在 Anchor V3（纯搜索 75.5%、G1 74.5%、G2 67.0%）。
