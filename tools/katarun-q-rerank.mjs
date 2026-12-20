// Katarun: Q-network as a reranker inside v2e's top-K candidate set.
// v2e performs the full beam search; Q(s,a) (trained on counterfactual
// returns) picks among the viable top candidates. This compares with the
// earlier state-value critic reranker (which was badly calibrated).
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { Worker, isMainThread, parentPort, workerData } from "node:worker_threads";
import { parseArgs } from "node:util";
import { Planner, PARAMS, STAGES, observe, legal, warmPlan, bestOf } from "../viewer/src/infinity.js";
import { readObservation } from "../viewer/src/ranked.js";
import { Match, summarise } from "../viewer/src/infinity-match.js";
import { policyFor, saveJSON } from "./infinity-arena.mjs";

const wasmBytes = readFileSync(new URL("../viewer/kf_infinity.wasm", import.meta.url));
const QDIR = resolve(process.env.KATARUN_QMODEL || "outputs/infinity/katarun/qmodel-v1");
function loadQ() {
  const meta = JSON.parse(readFileSync(resolve(QDIR, "qmodel.json"), "utf8"));
  const raw = readFileSync(resolve(QDIR, "qmodel.bin"));
  return { meta, w: new Float32Array(raw.buffer, raw.byteOffset, raw.byteLength / 4) };
}
function qforward(q, x) {
  const { meta, w } = q; let a = x;
  for (let li = 0; li < meta.layers.length; li++) {
    const { in: input, out, w: wo, b } = meta.layers[li];
    const y = new Float32Array(out); const last = li === meta.layers.length - 1;
    for (let j = 0; j < out; j++) {
      let s = w[b + j], k = wo + j * input;
      for (let i = 0; i < input; i++) s += w[k + i] * a[i];
      y[j] = last ? s : (s > 0 ? s : 0);
    }
    a = y;
  }
  return a;
}
function recordsFor(planner, board, warm, o) {
  planner.load(board, o.params, warm);
  const acts = legal(board);
  if (!board[25] || (!board[31] && !board[7])) return { top: { action: 8, record: undefined }, all: [] };
  let records;
  for (const d of [...STAGES.filter((n) => n < o.depth), o.depth]) records = acts.map((a) => planner.search(a, d, o.width));
  records.sort((a, b) => b[1] - a[1] || a[0] - b[0]);
  return { top: { action: records[0][0], record: records[0] }, all: records };
}

async function runGames(o) {
  const { instance: { exports: w } } = await WebAssembly.instantiate(wasmBytes);
  const policy = policyFor(o.opponent);
  const planner = new Planner(w), q = loadQ();
  try {
    for (const [seed, seat] of o.games) {
      const m = new Match(w, { seed, seat, opponent: o.opponent, adaptive: true, record: false }, policy);
      let warm = [];
      try {
        while (!m.winner) {
          const board = m.board();
          const { top, all } = recordsFor(planner, board, warm, o);
          let choice = { action: top.action, record: top.record, nodes: 0, ms: 0 };
          if (all.length) {
            const viable = all.slice(0, o.topK).filter((r) => r[8] === 0);
            if (viable.length > 1) {
              const info = readObservation(w, m.handle, seat);
              const qv = qforward(q, info.observation);
              let best = viable[0];
              for (const r of viable) if (qv[r[0]] > qv[best[0]]) best = r;
              choice = { action: best[0], record: best, nodes: 0, ms: 0 };
            }
          }
          warm = warmPlan(choice.record);
          m.step(choice, m.opponentAction());
          if (m.frames > 910) throw Error("settlement did not end");
        }
        parentPort.postMessage(m.result());
      } finally { m.close(); }
    }
  } finally { planner.close(); }
}

function args() {
  const { values: a } = parseArgs({ options: {
    opponent: { type: "string", default: "hybrid_night2" }, seed: { type: "string", default: "770000" },
    maps: { type: "string", default: "8" }, threads: { type: "string", default: "8" },
    depth: { type: "string", default: "96" }, width: { type: "string", default: "3" },
    topK: { type: "string", default: "3" }, params: { type: "string", default: PARAMS.join(",") },
    seat: { type: "string", default: "both" }, quiet: { type: "boolean", default: false },
    dir: { type: "string", default: "outputs/infinity/katarun/qrerank-v1" },
  } });
  for (const k of ["seed", "maps", "threads", "depth", "width", "topK"])
    if (!Number.isInteger(+a[k]) || +a[k] < 1) throw Error("Invalid " + k);
  for (const k of ["seed", "maps", "threads", "depth", "width", "topK"]) a[k] = +a[k];
  if (!["both", "0", "1"].includes(a.seat)) throw Error("Invalid seat");
  return { ...a, params: a.params.split(",").map(Number) };
}

if (!isMainThread && workerData?.qrerank) await runGames(workerData.opts);
else if (isMainThread) {
  const o = args(), started = performance.now();
  const games = [];
  for (let i = 0; i < o.maps; i++) for (const seat of o.seat === "both" ? [0, 1] : [+o.seat])
    games.push([(o.seed + i) >>> 0, seat]);
  const n = Math.min(o.threads, games.length), per = Math.ceil(games.length / n), results = [];
  await Promise.all(Array.from({ length: n }, (_, i) => new Promise((res, rej) => {
    const mine = games.slice(i * per, (i + 1) * per);
    if (!mine.length) return res();
    const w = new Worker(new URL(import.meta.url), { workerData: { qrerank: true, opts: { ...o, wid: i, games: mine } } });
    w.on("message", r => { results.push(r); if (!o.quiet) console.log(results.length, r.seed, r.seat, r.outcome, r.frames); });
    w.on("error", rej);
    w.on("exit", code => code === 0 ? res() : rej(Error("worker exit " + code)));
  })));
  results.sort((a, b) => a.seed - b.seed || a.seat - b.seat);
  const summary = summarise(results);
  const batch = { mode: "katarun-qrerank-v1", options: o, summary, seconds: (performance.now() - started) / 1000, results };
  saveJSON(resolve(o.dir, "summary.json"), batch);
  console.log(JSON.stringify({ ...summary, seconds: batch.seconds }));
}
