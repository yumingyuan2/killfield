// Deep-clone rollout experiment: our candidate action -> the opponent's exact
// deterministic next action (from its HybridPolicy) -> evaluate the resulting
// cloned state with Infinity's own search. This is a one-step lookahead whose
// value function is v2e; it needs the kf_clone export in kf_infinity.wasm.
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { Worker, isMainThread, parentPort, workerData } from "node:worker_threads";
import { parseArgs } from "node:util";
import { Planner, PARAMS, STAGES, VERSION, legal, observe, warmPlan } from "../viewer/src/infinity.js";
import { readObservation } from "../viewer/src/ranked.js";
import { Match, summarise } from "../viewer/src/infinity-match.js";
import { fixedChoice, policyFor, saveJSON } from "./infinity-arena.mjs";

const wasmBytes = readFileSync(new URL("../viewer/kf_infinity.wasm", import.meta.url));

// kf_clone deliberately has agent_enabled=false. kf_step clears hybrid controls
// unless agent_enabled[i] is true (an enabled-but-absent agent is a no-op).
// Re-enable the flag so actions written by kf_set_hybrid_action actually apply.
function activeClone(w, h) {
  const c = w.kf_clone(h);
  w.kf_set_mpc_enabled(c, 0, 1);
  w.kf_set_mpc_enabled(c, 1, 1);
  return c;
}
const OPPONENTS = new Set(["hybrid", "anchor_v3", "hybrid_night2"]);

function allRecords(planner, board, warm, o) {
  const started = performance.now();
  planner.load(board, o.params, warm);
  if (!board[25] || (!board[31] && !board[7])) return { records: [], ms: 0, nodes: 0 };
  const actions = legal(board);
  const defs = [...STAGES.filter((n) => n < o.depth), o.depth];
  let records, nodes = 0;
  for (const d of defs) {
    records = actions.map((a) => planner.search(a, d, o.width));
    nodes = records.reduce((n, r) => n + r[3], 0);
  }
  records.sort((a, b) => b[1] - a[1] || a[0] - b[0]);
  return { records, ms: performance.now() - started, nodes };
}

function valueAfter(w, planner, h, seat, action, oppAction, o, lin) {
  const hc = activeClone(w, h);
  try {
    w.kf_set_hybrid_action(hc, seat, action);
    w.kf_set_hybrid_action(hc, 1 - seat, oppAction);
    w.kf_step(hc);
    const b = observe(w, hc, seat, true);
    if (!b[31]) return 1000 + (b[25] ? 500 : 0); // opponent dead / both dead
    if (!b[25]) return -1000;
    if (o.useCritic) {
      const info = readObservation(w, hc, seat);
      let s = lin.b;
      for (let i = 0; i < 1028; i++) s += lin.w[i] * info.observation[i];
      return s;
    }
    planner.load(b, o.params, []);
    let best = -Infinity;
    for (const a of legal(b)) {
      const r = planner.search(a, o.evalDepth, o.evalWidth);
      if (r[1] > best) best = r[1];
    }
    return best;
  } finally { w.kf_free(hc); }
}

function terminalValue(board) {
  const me = board[25] > 0.5, them = board[31] > 0.5;
  if (me && !them) return 1;
  if (!me && them) return -1;
  if (!me && !them) return -0.1;
  return null;
}

// Multi-step rollout: our candidate action, then H-1 frames where we follow a
// shallow v2e policy and the opponent follows its exact HybridPolicy argmax.
function rolloutValue(w, planner, policy, h, seat, action, oppAction, o, lin) {
  const hc = activeClone(w, h);
  try {
    w.kf_set_hybrid_action(hc, seat, action);
    w.kf_set_hybrid_action(hc, 1 - seat, oppAction);
    w.kf_step(hc);
    let b = observe(w, hc, seat, true);
    let tv = terminalValue(b);
    if (tv !== null) return tv;
    const shallow = { ...o, depth: o.rolloutDepth, width: 1 };
    for (let step = 1; step < o.rolloutH; step++) {
      const oi = readObservation(w, hc, 1 - seat);
      const lg = policy.logits(oi.observation, oi.mask, oi.dodge);
      let oa = 0;
      for (let i = 1; i < 18; i++) if (lg[i] > lg[oa]) oa = i;
      const board = observe(w, hc, seat, true);
      const c = fixedChoice(planner, board, [], shallow);
      w.kf_set_hybrid_action(hc, seat, c.action);
      w.kf_set_hybrid_action(hc, 1 - seat, oa);
      w.kf_step(hc);
      b = observe(w, hc, seat, true);
      tv = terminalValue(b);
      if (tv !== null) return tv;
    }
    const info = readObservation(w, hc, seat);
    let s = lin.b;
    for (let i = 0; i < 1028; i++) s += lin.w[i] * info.observation[i];
    return s;
  } finally { w.kf_free(hc); }
}

async function runGames(o) {
  const { instance: { exports: w } } = await WebAssembly.instantiate(wasmBytes);
  if (typeof w.kf_clone !== "function") throw Error("wasm lacks kf_clone");
  const policy = policyFor(o.opponent);
  const planner = new Planner(w);
  const lin = o.useCritic
    ? JSON.parse(readFileSync("outputs/infinity/challenge/critic-small/small_values.json", "utf8")).linear
    : null;
  try {
    for (const [seed, seat] of o.games) {
      const m = new Match(w, { seed, seat, opponent: o.opponent, adaptive: true, record: false }, null);
      let warm = [];
      let changed = 0, total = 0;
      try {
        while (!m.winner) {
          const board = m.board();
          // Exact deterministic opponent action for this tick (same public
          // observation the opponent itself sees).
          const info = readObservation(w, m.handle, 1 - seat);
          const logits = policy.logits(info.observation, info.mask, info.dodge);
          let oppAction = 0;
          for (let i = 1; i < 18; i++) if (logits[i] > logits[oppAction]) oppAction = i;

          const { records, nodes } = allRecords(planner, board, warm, o);
          let choice;
          if (!records.length) {
            choice = { action: 8, nodes: 0, ms: 0 };
            warm = [];
          } else {
            const reachable = records.slice(0, o.topK).filter((r) => r[8] === 0);
            const baseline = reachable[0] ?? records[0];
            let best = baseline, bestValue = -Infinity;
            if (o.rollout) {
              for (const r of reachable) {
                const value = o.rolloutH > 0
                  ? rolloutValue(w, planner, policy, m.handle, seat, r[0], oppAction, o, lin)
                  : valueAfter(w, planner, m.handle, seat, r[0], oppAction, o, lin);
                // tiny baseline bonus to keep the original action on ties
                const adjusted = value + (r === baseline ? 1e-6 : 0);
                if (adjusted > bestValue) { bestValue = adjusted; best = r; }
              }
            }
            total += 1;
            if (best[0] !== baseline[0]) changed += 1;
            choice = { action: best[0], record: best, nodes,
              ms: 0 };
            warm = warmPlan(best);
          }
          m.step(choice, oppAction);
          if (m.frames > 910) throw Error("settlement did not end");
        }
        parentPort.postMessage({ ...m.result(), changed, total });
      } finally { m.close(); }
    }
  } finally { planner.close(); }
}

function args() {
  const { values: a } = parseArgs({ options: {
    opponent: { type: "string", default: "hybrid_night2" }, seed: { type: "string", default: "810000" },
    maps: { type: "string", default: "8" }, threads: { type: "string", default: "8" },
    depth: { type: "string", default: "96" }, width: { type: "string", default: "3" },
    evalDepth: { type: "string", default: "24" }, evalWidth: { type: "string", default: "2" },
    topK: { type: "string", default: "3" }, rollout: { type: "boolean", default: true },
    useCritic: { type: "boolean", default: false },
    rolloutH: { type: "string", default: "0" }, rolloutDepth: { type: "string", default: "24" },
    params: { type: "string", default: PARAMS.join(",") },
    seat: { type: "string", default: "both" }, quiet: { type: "boolean", default: false },
    dir: { type: "string", default: "outputs/infinity/challenge/v6-rollout" },
  } });
  if (!OPPONENTS.has(a.opponent)) throw Error("rollout opponent must be hybrid-family");
  for (const k of ["seed", "maps", "threads", "depth", "width", "evalDepth", "evalWidth", "topK"])
    if (!Number.isInteger(+a[k]) || +a[k] < 1) throw Error("Invalid " + k);
  for (const k of ["seed", "maps", "threads", "depth", "width", "evalDepth", "evalWidth", "topK"]) a[k] = +a[k];
  a.rolloutH = +a.rolloutH || 0; a.rolloutDepth = +a.rolloutDepth || 24;
  if (!["both", "0", "1"].includes(a.seat)) throw Error("Invalid seat");
  return { ...a, params: a.params.split(",").map(Number) };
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
    const worker = new Worker(new URL(import.meta.url), { workerData: { rollout: true, opts } });
    worker.on("message", (r) => { results.push(r); if (!options.quiet) console.log(results.length, r.seed, r.seat, r.outcome, r.frames); });
    worker.on("error", rej);
    worker.on("exit", (code) => code === 0 ? res() : rej(Error("Worker exited " + code)));
  })));
  results.sort((a, b) => a.seed - b.seed || a.seat - b.seat);
  const summary = summarise(results);
  const batch = { mode: "development-clone-rollout", version: VERSION, options, summary,
    seconds: (performance.now() - started) / 1000, results };
  saveJSON(resolve(options.dir, "summary.json"), batch);
  console.log(JSON.stringify({ ...summary, seconds: batch.seconds }));
  return batch;
}

if (!isMainThread && workerData?.rollout) await runGames(workerData.opts);
else if (isMainThread) await runBatch(args());
