// Clone-state beam search with a supervised value critic and an exact
// deterministic opponent policy (Hybrid family). This is the actual option-3
// experiment: leaf values are the trained critic-v1 head (v2e fine-tuned trunk).
import { readFileSync, existsSync } from "node:fs";
import { resolve, dirname } from "node:path";
import { Worker, isMainThread, parentPort, workerData } from "node:worker_threads";
import { parseArgs } from "node:util";
import { legal, observe, VERSION } from "../viewer/src/infinity.js";
import { readObservation } from "../viewer/src/ranked.js";
import { Match, summarise } from "../viewer/src/infinity-match.js";
import { policyFor, saveJSON } from "./infinity-arena.mjs";

const wasmBytes = readFileSync(new URL("../viewer/kf_infinity.wasm", import.meta.url));
const CRITIC_DIR = resolve("outputs/infinity/challenge/critic-small");

// kf_clone leaves agent_enabled=false; kf_step then clears any hybrid controls.
// Re-enable the flag (no agent attached) so simulated actions actually apply.
function activeClone(w, h) {
  const c = w.kf_clone(h);
  w.kf_set_mpc_enabled(c, 0, 1);
  w.kf_set_mpc_enabled(c, 1, 1);
  return c;
}

function loadLinearValue() {
  // Raw-1028 linear critic (val AUC 0.855 on held-out games). One dot product
  // per leaf instead of the expensive HybridPolicy trunk forward.
  const d = JSON.parse(readFileSync(resolve(CRITIC_DIR, "small_values.json"), "utf8")).linear;
  return { w: Float32Array.from(d.w), b: d.b };
}

function linearValue(lin, obs) {
  let s = lin.b;
  for (let i = 0; i < 1028; i++) s += lin.w[i] * obs[i];
  return s;
}

function argmax18(logits) {
  let a = 0;
  for (let i = 1; i < 18; i++) if (logits[i] > logits[a]) a = i;
  return a;
}

function terminalValue(board) {
  const me = board[25] > 0.5, them = board[31] > 0.5;
  if (me && !them) return 1;
  if (!me && them) return -1;
  if (!me && !them) return -0.1;
  return null;
}

function free(nodes) { for (const n of nodes) if (n.h) { nodes.wasm.kf_free(n.h); n.h = 0; } }

async function runGames(o) {
  const { instance: { exports: w } } = await WebAssembly.instantiate(wasmBytes);
  if (typeof w.kf_clone !== "function") throw Error("wasm lacks kf_clone");
  const oppPolicy = policyFor(o.opponent);
  const lin = loadLinearValue();
  try {
    for (const [seed, seat] of o.games) {
      const m = new Match(w, { seed, seat, opponent: o.opponent, adaptive: true, record: false }, null);
      try {
        while (!m.winner) {
          m.board(); // populates m.view (stats)
          // Exact deterministic opponent action for this tick.
          const oppInfo = readObservation(w, m.handle, 1 - seat);
          const oppAction = argmax18(oppPolicy.logits(oppInfo.observation, oppInfo.mask, oppInfo.dodge));

          // ---- beam search over our own actions ----
          let beam = [];
          {
            const board = observe(w, m.handle, seat, true);
            const acts = legal(board);
            for (const a of acts) {
              const hc = activeClone(w, m.handle);
              w.kf_set_hybrid_action(hc, seat, a);
              w.kf_set_hybrid_action(hc, 1 - seat, oppAction);
              w.kf_step(hc);
              const b = observe(w, hc, seat, true);
              const t = terminalValue(b);
              let v;
              if (t !== null) v = t;
              else { const info = readObservation(w, hc, seat); v = linearValue(lin, info.observation); }
              beam.push({ h: hc, val: v, first: a, act: a, live: t === null });
            }
          }
          for (let depth = 1; depth < o.depth; depth++) {
            if (!beam.some((n) => n.live)) break;
            const next = [];
            for (const n of beam) {
              if (!n.live) continue;
              const board = observe(w, n.h, seat, true);
              const acts = legal(board);
              const oi = readObservation(w, n.h, 1 - seat);
              const oa = argmax18(oppPolicy.logits(oi.observation, oi.mask, oi.dodge));
              for (const a of acts) {
                const hc = activeClone(w, n.h);
                w.kf_set_hybrid_action(hc, seat, a);
                w.kf_set_hybrid_action(hc, 1 - seat, oa);
                w.kf_step(hc);
                const b = observe(w, hc, seat, true);
                const t = terminalValue(b);
                let v;
                if (t !== null) v = t;
                else { const info = readObservation(w, hc, seat); v = linearValue(lin, info.observation); }
                next.push({ h: hc, val: v, first: n.first, act: a, live: t === null });
              }
            }
            if (!next.length) break;
            next.sort((a, b) => b.val - a.val);
            const old = beam;
            beam = next.slice(0, o.width);
            const keep = o.keepFire | 0;
            if (keep > 0) {
              // Make sure the narrow beam keeps some firing branches alive:
              // a fired shot only pays off several frames later, while its
              // immediate consumed-ammo value is slightly negative.
              const fireKey = (n) => (o.keepFirst ? n.first : n.act) & 1;
              let have = beam.filter((n) => fireKey(n) === 1).length;
              for (const cand of next) {
                if (have >= keep) break;
                if (fireKey(cand) !== 1 || beam.includes(cand)) continue;
                // replace lowest-valued non-fire member
                let wi = -1;
                for (let i = beam.length - 1; i >= 0; i--) if (fireKey(beam[i]) === 0) { wi = i; break; }
                if (wi < 0) break;
                beam[wi] = cand; have++;
              }
            }
            const keepSet = new Set(beam);
            for (const n of next) if (!keepSet.has(n)) w.kf_free(n.h);
            for (const n of old) w.kf_free(n.h);
            if (!beam.some((x) => x.live)) break;
          }
          beam.sort((a, b) => b.val - a.val);
          const chosen = beam[0].first;
          for (const n of beam) if (n.h) w.kf_free(n.h);
          m.step({ action: chosen, nodes: 0, ms: 0 }, oppAction);
          if (m.frames > 910) throw Error("settlement did not end");
        }
        parentPort.postMessage(m.result());
      } finally { m.close(); }
    }
  } finally { /* valuePolicy has no close */ }
}

function args() {
  const { values: a } = parseArgs({ options: {
    opponent: { type: "string", default: "hybrid_night2" }, seed: { type: "string", default: "810000" },
    maps: { type: "string", default: "8" }, threads: { type: "string", default: "8" },
    depth: { type: "string", default: "8" }, width: { type: "string", default: "4" },
    keepFire: { type: "string", default: "0" },
    keepFirst: { type: "boolean", default: false },
    seat: { type: "string", default: "both" }, quiet: { type: "boolean", default: false },
    dir: { type: "string", default: "outputs/infinity/challenge/v7-beam" },
  } });
  for (const k of ["seed", "maps", "threads", "depth", "width"])
    if (!Number.isInteger(+a[k]) || +a[k] < 1) throw Error("Invalid " + k);
  for (const k of ["seed", "maps", "threads", "depth", "width"]) a[k] = +a[k];
  a.keepFire = +a.keepFire || 0;
  if (!["both", "0", "1"].includes(a.seat)) throw Error("Invalid seat");
  return a;
}

async function runBatch(options) {
  const started = performance.now();
  const games = [];
  for (let i = 0; i < options.maps; i++) for (const seat of options.seat === "both" ? [0, 1] : [+options.seat])
    games.push([(options.seed + i) >>> 0, seat]);
  const n = Math.min(options.threads, games.length);
  const results = [];
  const per = Math.ceil(games.length / n);
  await Promise.all(Array.from({ length: n }, (_, i) => new Promise((res, rej) => {
    const mine = games.slice(i * per, (i + 1) * per);
    if (!mine.length) return res();
    const opts = { ...options, games: mine };
    const worker = new Worker(new URL(import.meta.url), { workerData: { beam: true, opts } });
    worker.on("message", (r) => { results.push(r); if (!options.quiet) console.log(results.length, r.seed, r.seat, r.outcome, r.frames); });
    worker.on("error", rej);
    worker.on("exit", (code) => code === 0 ? res() : rej(Error("Worker exited " + code)));
  })));
  results.sort((a, b) => a.seed - b.seed || a.seat - b.seat);
  const summary = summarise(results);
  const batch = { mode: "development-clone-beam", version: VERSION, options, summary,
    seconds: (performance.now() - started) / 1000, results };
  saveJSON(resolve(options.dir, "summary.json"), batch);
  console.log(JSON.stringify({ ...summary, seconds: batch.seconds }));
  return batch;
}

if (!isMainThread && workerData?.beam) await runGames(workerData.opts);
else if (isMainThread) await runBatch(args());
