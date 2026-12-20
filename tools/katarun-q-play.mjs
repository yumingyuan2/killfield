// Greedy controller from our trained action-Q MLP (qmodel-v1). No search:
// observation 1028 -> 18 Q values -> argmax over legal actions.
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { Worker, isMainThread, parentPort, workerData } from "node:worker_threads";
import { parseArgs } from "node:util";
import { legal } from "../viewer/src/infinity.js";
import { readObservation } from "../viewer/src/ranked.js";
import { Match, summarise } from "../viewer/src/infinity-match.js";
import { policyFor, saveJSON } from "./infinity-arena.mjs";

const wasmBytes = readFileSync(new URL("../viewer/kf_infinity.wasm", import.meta.url));
const QDIR = resolve("outputs/infinity/katarun/qmodel-v1");

function loadQ() {
  const meta = JSON.parse(readFileSync(resolve(QDIR, "qmodel.json"), "utf8"));
  const raw = readFileSync(resolve(QDIR, "qmodel.bin"));
  const w = new Float32Array(raw.buffer, raw.byteOffset, raw.byteLength / 4);
  return { meta, w };
}
function qforward(q, x) {
  const { meta, w } = q;
  let a = x;
  for (let li = 0; li < meta.layers.length; li++) {
    const { in: input, out, w: wo, b } = meta.layers[li];
    const y = new Float32Array(out);
    const last = li === meta.layers.length - 1;
    for (let j = 0; j < out; j++) {
      let s = w[b + j], k = wo + j * input;
      for (let i = 0; i < input; i++) s += w[k + i] * a[i];
      y[j] = last ? s : (s > 0 ? s : 0);
    }
    a = y;
  }
  return a;
}

async function runGames(o) {
  const { instance: { exports: w } } = await WebAssembly.instantiate(wasmBytes);
  const policy = policyFor(o.opponent);
  const q = loadQ();
  for (const [seed, seat] of o.games) {
    const m = new Match(w, { seed, seat, opponent: o.opponent, adaptive: true, record: false }, policy);
    try {
      while (!m.winner) {
        const board = m.board();
        const acts = legal(board);
        const info = readObservation(w, m.handle, seat);
        const z = qforward(q, info.observation);
        let best = acts[0];
        for (const a of acts) if (z[a] > z[best]) best = a;
        // On pure settlement (tank dead) just use v2e-like neutral action.
        if (!board[25] || !board[31]) best = 8;
        m.step({ action: best, nodes: 0, ms: 0 }, m.opponentAction());
        if (m.frames > 910) throw Error("settlement did not end");
      }
      parentPort.postMessage(m.result());
    } finally { m.close(); }
  }
}

function args() {
  const { values: a } = parseArgs({ options: {
    opponent: { type: "string", default: "hybrid_night2" }, seed: { type: "string", default: "770000" },
    maps: { type: "string", default: "8" }, threads: { type: "string", default: "8" },
    seat: { type: "string", default: "both" }, quiet: { type: "boolean", default: false },
    dir: { type: "string", default: "outputs/infinity/katarun/qplay-v1-night2" },
  } });
  for (const k of ["seed", "maps", "threads"]) if (!Number.isInteger(+a[k]) || +a[k] < 1) throw Error("Invalid " + k);
  for (const k of ["seed", "maps", "threads"]) a[k] = +a[k];
  if (!["both", "0", "1"].includes(a.seat)) throw Error("Invalid seat");
  return a;
}

if (!isMainThread && workerData?.qplay) await runGames(workerData.opts);
else if (isMainThread) {
  const o = args(); const started = performance.now();
  const games = [];
  for (let i = 0; i < o.maps; i++) for (const seat of o.seat === "both" ? [0, 1] : [+o.seat])
    games.push([(o.seed + i) >>> 0, seat]);
  const n = Math.min(o.threads, games.length), per = Math.ceil(games.length / n), results = [];
  await Promise.all(Array.from({ length: n }, (_, i) => new Promise((res, rej) => {
    const mine = games.slice(i * per, (i + 1) * per);
    if (!mine.length) return res();
    const w = new Worker(new URL(import.meta.url), { workerData: { qplay: true, opts: { ...o, wid: i, games: mine } } });
    w.on("message", r => { results.push(r); if (!o.quiet) console.log(results.length, r.seed, r.seat, r.outcome, r.frames); });
    w.on("error", rej);
    w.on("exit", code => code === 0 ? res() : rej(Error("worker exit " + code)));
  })));
  results.sort((a, b) => a.seed - b.seed || a.seat - b.seat);
  const summary = summarise(results);
  const batch = { mode: "katarun-qplay-v1", options: o, summary, seconds: (performance.now() - started) / 1000, results };
  saveJSON(resolve(o.dir, "summary.json"), batch);
  console.log(JSON.stringify({ ...summary, seconds: batch.seconds }));
}
