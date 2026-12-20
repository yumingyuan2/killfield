// Aggregate outputs/infinity/benchmark/v1 into a Markdown table and JSON.
import { readFileSync, writeFileSync, existsSync } from "node:fs";
import { resolve } from "node:path";
const root = resolve(process.argv[2] || "outputs/infinity/benchmark/v1");
const models = [
  ["infinity", "Infinity（纯搜索）"],
  ["infinity_g1", "Infinity G1"],
  ["infinity_g2", "Infinity G2"],
];
const opponents = ["laika", "hybrid", "anchor_v3", "hybrid_night2", "killfield", "challenge_u38"];
const opponentLabel = { laika: "Laika", hybrid: "Hybrid", anchor_v3: "Anchor V3", hybrid_night2: "Hybrid Night2", killfield: "Killfield", challenge_u38: "KataRun2 u38" };
const z = 1.959963984540054;
function wilson(w, n) {
  const p = w / n, d = 1 + z * z / n;
  const c = (p + z * z / (2 * n)) / d;
  const h = z * Math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d;
  return [Math.max(0, c - h), Math.min(1, c + h)];
}
const cells = {}, missing = [];
for (const [m] of models) for (const o of opponents) {
  const f = resolve(root, m, o, "summary.json");
  if (!existsSync(f)) { missing.push(m + "/" + o); continue; }
  const b = JSON.parse(readFileSync(f, "utf8")), s = b.summary, opt = b.options;
  const checks = { maps: 100, seed: 12000000, threads: 16, depth: 96, width: 3, opponent: o, seat: "both" };
  for (const [k, v] of Object.entries(checks)) if (opt[k] !== v) throw Error(`${m}/${o}: option ${k}=${opt[k]} expected ${v}`);
  if (s.total !== s.win + s.loss + s.double + s.timeout || s.total !== 200 || b.results.length !== 200)
    throw Error(`${m}/${o}: count mismatch`);
  const bySeat = [0, 1].map(seat => {
    const rs = b.results.filter(r => r.seat === seat);
    return { games: rs.length, win: rs.filter(r => r.outcome === "win").length,
      loss: rs.filter(r => r.outcome === "loss").length,
      double: rs.filter(r => r.outcome === "double").length,
      timeout: rs.filter(r => r.outcome === "timeout").length };
  });
  if (bySeat[0].games !== 100 || bySeat[1].games !== 100) throw Error(`${m}/${o}: seat counts`);
  const ci = wilson(s.win, s.total);
  cells[m + "/" + o] = { win: s.win, loss: s.loss, double: s.double, timeout: s.timeout,
    total: s.total, winRate: s.win / s.total, ci95: ci, bySeat, version: b.version, seconds: b.seconds };
}
if (missing.length) { console.log("INCOMPLETE", missing); process.exit(1); }
const out = { root, protocol: { mode: "fixed-work development arena", seed: 12000000, maps: 100,
  bothSeats: true, gamesPerCell: 200, depth: 96, width: 3, threads: 16 }, models, opponents, cells };
// pooled totals per model (all six opponents equally weighted)
const totals = {};
for (const [m] of models) {
  const c = opponents.map(o => cells[m + "/" + o]);
  const win = c.reduce((a, x) => a + x.win, 0), n = c.reduce((a, x) => a + x.total, 0);
  totals[m] = { win, total: n, winRate: win / n, ci95: wilson(win, n) };
}
out.totals = totals;
const md = [];
md.push("# Infinity 系列 benchmark（2026-12-20）", "");
md.push("**协议**：离线固定工作量开发 arena，共享全新种子 `12000000`，100 张地图 × 双座位 = **每格 200 局**；",
  "全部 Infinity 模型使用 `--depth 96 --width 3 --threads 16`。G1 加 `--guide`，G2 加 `--g2`，",
  "纯搜索不加模型参数。胜率 = 胜局 / 全部 200 局；**双杀、超时不计胜但保留在分母**。", "");
md.push("| Infinity 模型 | " + opponents.map(o => opponentLabel[o]).join(" | ") + " | 合计 |");
md.push("|---|" + opponents.map(() => "---:").join("|") + "|---:|");
for (const [m] of models) {
  const row = opponents.map(o => { const c = cells[m + "/" + o]; return `${(100 * c.winRate).toFixed(1)}%`; });
  md.push(`| ${models.find(x => x[0] === m)[1]} | ${row.join(" | ")} | ${(100 * totals[m].winRate).toFixed(1)}% |`);
}
md.push("", "详细计数（胜–负–双杀–超时）：", "");
md.push("| 模型 | " + opponents.map(o => opponentLabel[o]).join(" | ") + " |");
md.push("|---|" + opponents.map(() => "---:").join("|") + "|");
for (const [m] of models) {
  const row = opponents.map(o => { const c = cells[m + "/" + o]; return `${c.win}-${c.loss}-${c.double}-${c.timeout}`; });
  md.push(`| ${models.find(x => x[0] === m)[1]} | ${row.join(" | ")} |`);
}
md.push("", "95% Wilson 区间（胜率）：", "");
md.push("| 模型 | " + opponents.map(o => opponentLabel[o]).join(" | ") + " |");
md.push("|---|" + opponents.map(() => "---:").join("|") + "|");
for (const [m] of models) {
  const row = opponents.map(o => { const c = cells[m + "/" + o]; return `${(100 * c.ci95[0]).toFixed(1)}–${(100 * c.ci95[1]).toFixed(1)}%`; });
  md.push(`| ${models.find(x => x[0] === m)[1]} | ${row.join(" | ")} |`);
}
md.push("", "按座位拆分的胜率（左/右 = 我方 seat 0 / seat 1，各 100 局）：", "");
md.push("| 模型 | " + opponents.map(o => opponentLabel[o]).join(" | ") + " |");
md.push("|---|" + opponents.map(() => "---:").join("|") + "|");
for (const [m] of models) {
  const row = opponents.map(o => { const c = cells[m + "/" + o]; return c.bySeat.map(s => (100 * s.win / s.games).toFixed(1) + "%").join(" / "); });
  md.push(`| ${models.find(x => x[0] === m)[1]} | ${row.join(" | ")} |`);
}
md.push("", "注：Killfield 是手写规划器，KataRun2 u38 是我此前导出的实验 PPO checkpoint（非 GPT 的 G1/G2/G3 系列）；Laika 是内建对手。",
  "本表是离线固定深度开发结果，不是网页 25 Hz 实时计时或正式排位结果。", "");
md.push("复现：`pwsh tools/run-infinity-benchmark.ps1 -Maps 100 -Seed 12000000 -Threads 16`（断点续跑，清空对应目录后重测）。");
out.markdown = md.join("\n") + "\n";
writeFileSync(resolve(root, "benchmark.json"), JSON.stringify(out, null, 2) + "\n");
writeFileSync(resolve(root, "benchmark.md"), out.markdown);
console.log(out.markdown);
console.log("TOTALS", JSON.stringify(totals));
