// Collect (observation, bullet mask, outcome) samples from real v2e Infinity
// games against a Hybrid-family opponent. Both seats are recorded. Output per
// worker: obs_<i>.f32 (1028 floats/sample), mask_<i>.u8 (10/sample),
// label_<i>.f32 (engine reward for that seat), gid_<i>.u32, seat_<i>.u8.
import { readFileSync, writeFileSync, mkdirSync } from "node:fs";
import { resolve } from "node:path";
import { Worker, isMainThread, parentPort, workerData } from "node:worker_threads";
import { parseArgs } from "node:util";
import { Planner, PARAMS, VERSION, observe, warmPlan } from "../viewer/src/infinity.js";
import { readObservation } from "../viewer/src/ranked.js";
import { Match } from "../viewer/src/infinity-match.js";
import { fixedChoice, policyFor, saveJSON } from "./infinity-arena.mjs";

const wasmBytes = readFileSync(new URL("../viewer/kf_infinity.wasm", import.meta.url));

function labels(outcome) {
  if (outcome === "win") return [1, -1];
  if (outcome === "loss") return [-1, 1];
  if (outcome === "double") return [-0.1, -0.1];
  return [-1, -1]; // timeout = engine draw reward
}

async function workerMain(o) {
  const { instance: { exports: w } } = await WebAssembly.instantiate(wasmBytes);
  const policy = policyFor(o.opponent);
  const planner = new Planner(w);
  const D = 1028, M = 10;
  let obsParts = [], maskParts = [], labelParts = [], gidParts = [], seatParts = [];
  let games = [];
  try {
    for (const [seed, seat] of o.games) {
      const m = new Match(w, { seed, seat, opponent: o.opponent, adaptive: true, record: false }, policy);
      const frameObs = []; // per sampled frame: {o0,o1,m0,m1}
      try {
        while (!m.winner) {
          if (!m.first && m.frames % o.stride === 0) {
            const a = readObservation(w, m.handle, 0), b = readObservation(w, m.handle, 1);
            frameObs.push({
              o0: a.observation.slice(0, D), o1: b.observation.slice(0, D),
              m0: Uint8Array.from(a.mask, Number), m1: Uint8Array.from(b.mask, Number),
            });
          }
          const choice = fixedChoice(planner, m.board(), m.warm, o);
          m.step(choice, m.opponentAction());
          if (m.frames > 910) throw Error("settlement did not end");
        }
        const r = m.result();
        const y = labels(r.outcome);
        games.push({ seed, seat, outcome: r.outcome, frames: r.frames, sampled: frameObs.length });
        let gid = games.length - 1;
        for (const f of frameObs) {
          for (const [obs, mask, si] of [[f.o0, f.m0, 0], [f.o1, f.m1, 1]]) {
            // Outcome is relative to the planner. The sampled seat is absolute.
            obsParts.push(obs); maskParts.push(mask); labelParts.push(y[si ^ seat]);
            gidParts.push(gid); seatParts.push(si);
          }
        }
      } finally { m.close(); }
    }
  } finally { planner.close(); }
  const n = labelParts.length;
  mkdirSync(o.dir, { recursive: true });
  const pre = resolve(o.dir, "w" + o.wid);
  const obs = new Float32Array(n * D); for (let i = 0; i < n; i++) obs.set(obsParts[i], i * D);
  writeFileSync(pre + "_obs.f32", Buffer.from(obs.buffer));
  const mask = new Uint8Array(n * M); for (let i = 0; i < n; i++) mask.set(maskParts[i], i * M);
  writeFileSync(pre + "_mask.u8", Buffer.from(mask.buffer));
  writeFileSync(pre + "_label.f32", Buffer.from(new Float32Array(labelParts).buffer));
  writeFileSync(pre + "_gid.u32", Buffer.from(new Uint32Array(gidParts).buffer));
  writeFileSync(pre + "_seat.u8", Buffer.from(new Uint8Array(seatParts)));
  saveJSON(pre + "_meta.json", { count: n, games, opponent: o.opponent, seed: o.seed, stride: o.stride,
    labels: "absolute-live-v1" });
  parentPort.postMessage({ wid: o.wid, count: n, games: games.length });
}

function args() {
  const { values: a } = parseArgs({ options: {
    opponent: { type: "string", default: "anchor_v3" }, seed: { type: "string", default: "900000" },
    maps: { type: "string", default: "20" }, threads: { type: "string", default: "16" },
    stride: { type: "string", default: "2" }, dir: { type: "string", default: "outputs/infinity/challenge/value-data" },
    depth: { type: "string", default: "96" }, width: { type: "string", default: "3" },
    params: { type: "string", default: PARAMS.join(",") },
  } });
  for (const k of ["seed", "maps", "threads", "stride", "depth", "width"])
    if (!Number.isInteger(+a[k]) || +a[k] < 1) throw Error("Invalid " + k);
  for (const k of ["seed", "maps", "threads", "stride", "depth", "width"]) a[k] = +a[k];
  return { ...a, params: a.params.split(",").map(Number) };
}

if (!isMainThread && workerData?.valueData) await workerMain(workerData.opts);
else if (isMainThread) {
  const o = args(); mkdirSync(o.dir, { recursive: true });
  const games = [];
  for (let i = 0; i < o.maps; i++) for (const s of [0, 1]) games.push([(o.seed + i) >>> 0, s]);
  const n = Math.min(o.threads, games.length), per = Math.ceil(games.length / n);
  await Promise.all(Array.from({ length: n }, (_, i) => new Promise((res, rej) => {
    const mine = games.slice(i * per, (i + 1) * per);
    if (!mine.length) return res();
    const w = new Worker(new URL(import.meta.url), { workerData: { valueData: true, opts: { ...o, wid: i, games: mine } } });
    w.on("message", r => { console.log("worker", r.wid, "samples", r.count); res(); });
    w.on("error", rej);
    w.on("exit", c => c === 0 ? null : rej(Error("worker exit " + c)));
  })));
  saveJSON(resolve(o.dir, "collection.json"), { ...o, version: VERSION, time: new Date().toISOString() });
  console.log("done", o.dir);
}
