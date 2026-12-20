// Direct Infinity-series head-to-head (fixed work):
// A and B each use fixedChoice with their own model option and independent
// Planner/warm state on the same pre-input snapshot. --a/--b:
//   infinity (base == v2e pure search), infinity_g1, infinity_g2
// This is the missing within-series comparison (the 3x6 benchmark deliberately
// measured non-Infinity opponents only).
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { Worker, isMainThread, parentPort, workerData } from "node:worker_threads";
import { parseArgs } from "node:util";
import { Planner, PARAMS, observe, warmPlan } from "../viewer/src/infinity.js";
import { Match, summarise } from "../viewer/src/infinity-match.js";
import { fixedChoice, loadGuide, saveJSON } from "./infinity-arena.mjs";
import { loadG2 } from "./infinity-g2-train-tree.mjs";

const wasmBytes = readFileSync(new URL("../viewer/kf_infinity.wasm", import.meta.url));
const ALIASES = { base: "infinity", pure: "infinity", g1: "infinity_g1", g2: "infinity_g2" };
const MODELS = ["infinity", "infinity_g1", "infinity_g2"];
function norm(x) { x = ALIASES[x] || x; if (!MODELS.includes(x)) throw Error("Unknown Infinity model " + x); return x; }
function modelFor(name) {
  if (name === "infinity") return null;
  if (name === "infinity_g1") return loadGuide();
  if (name === "infinity_g2") return loadG2();
}

async function runGames(o) {
  const { instance: { exports: w } } = await WebAssembly.instantiate(wasmBytes);
  const pma = new Planner(w), pmb = new Planner(w);
  const ma = modelFor(o.a), mb = modelFor(o.b);
  const oa = { ...o, params: [...PARAMS], model: ma }, ob = { ...o, params: [...PARAMS], model: mb };
  try {
    for (const [seed, seat] of o.games) {
      const other = 1 - seat;
      const m = new Match(w, { seed, seat, opponent: "anchor_v3", record: false, adaptive: true }, null);
      let wa = [], wb = [];
      try {
        while (!m.winner) {
          const ba = m.board();
          const bb = observe(w, m.handle, other, true);
          const ca = fixedChoice(pma, ba, wa, oa);
          const cb = fixedChoice(pmb, bb, wb, ob);
          wa = warmPlan(ca.record); wb = warmPlan(cb.record);
          m.step(ca, cb.action);
          if (m.frames > 910) throw Error("settlement did not end");
        }
        parentPort.postMessage(m.result());
      } finally { m.close(); }
    }
  } finally { pma.close(); pmb.close(); }
}

function args() {
  const { values: a } = parseArgs({ options: {
    a: { type: "string", default: "infinity" }, b: { type: "string", default: "infinity_g1" },
    seed: { type: "string", default: "13000000" }, maps: { type: "string", default: "100" },
    threads: { type: "string", default: "16" }, depth: { type: "string", default: "96" },
    width: { type: "string", default: "3" }, seat: { type: "string", default: "both" },
    quiet: { type: "boolean", default: false },
    dir: { type: "string", default: "outputs/infinity/benchmark/h2h-v1" },
  } });
  for (const k of ["seed", "maps", "threads", "depth", "width"]) if (!Number.isInteger(+a[k]) || +a[k] < 1) throw Error("Invalid " + k);
  for (const k of ["seed", "maps", "threads", "depth", "width"]) a[k] = +a[k];
  if (!["both", "0", "1"].includes(a.seat)) throw Error("Invalid seat");
  return { ...a, a: norm(a.a), b: norm(a.b) };
}

if (!isMainThread && workerData?.h2h) await runGames(workerData.opts);
else if (isMainThread) {
  const o = args();
  if (o.a === o.b) throw Error("Head-to-head needs two different models");
  const started = performance.now();
  const games = [];
  for (let i = 0; i < o.maps; i++) for (const seat of o.seat === "both" ? [0, 1] : [+o.seat])
    games.push([(o.seed + i) >>> 0, seat]);
  const n = Math.min(o.threads, games.length), per = Math.ceil(games.length / n), results = [];
  await Promise.all(Array.from({ length: n }, (_, i) => new Promise((res, rej) => {
    const mine = games.slice(i * per, (i + 1) * per);
    if (!mine.length) return res();
    const w = new Worker(new URL(import.meta.url), { workerData: { h2h: true, opts: { ...o, wid: i, games: mine } } });
    w.on("message", r => { results.push(r); if (!o.quiet) console.log(results.length, r.seed, r.seat, r.outcome, r.frames); });
    w.on("error", rej);
    w.on("exit", code => code === 0 ? res() : rej(Error("worker exit " + code)));
  })));
  results.sort((x, y) => x.seed - y.seed || x.seat - y.seat);
  const summary = summarise(results);
  const batch = { mode: "infinity-head-to-head-v1", options: o, summary, seconds: (performance.now() - started) / 1000, results };
  saveJSON(resolve(o.dir, "summary.json"), batch);
  console.log(JSON.stringify({ ...summary, seconds: batch.seconds }));
}
