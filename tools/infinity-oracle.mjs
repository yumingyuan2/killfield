// "Oracle prior" experiment: the opponent is one of the deterministic
// HybridPolicy networks. We can evaluate its logits on the same public
// observation the browser uses and feed the predicted movement prior into
// Infinity's Forecast (board words 12..21) before planning.
//
// This is a model-based search combination: neural opponent model -> search.
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { Worker, isMainThread, parentPort, workerData } from "node:worker_threads";
import { parseArgs } from "node:util";
import { Planner, PARAMS, STAGES, VERSION, legal, observe, warmPlan } from "../viewer/src/infinity.js";
import { readObservation } from "../viewer/src/ranked.js";
import { Match, summarise } from "../viewer/src/infinity-match.js";
import { policyFor, saveJSON } from "./infinity-arena.mjs";

const wasmBytes = readFileSync(new URL("../viewer/kf_infinity.wasm", import.meta.url));
const OPPONENTS = new Set(["hybrid", "anchor_v3", "hybrid_night2"]);

function softmax9(logits) {
  const vals = [];
  for (let m = 0; m < 9; m++) {
    const a = logits[m * 2], b = logits[m * 2 + 1];
    // P(movement m) = softmax over both fire variants, then
    // P(fire | m) = sigmoid(b - a).
    const mx = Math.max(a, b);
    vals.push(mx + Math.log(Math.exp(a - mx) + Math.exp(b - mx)));
  }
  let max = Math.max(...vals);
  let sum = 0;
  const p = vals.map(v => Math.exp(v - max));
  for (const v of p) sum += v;
  for (let i = 0; i < 9; i++) p[i] /= sum;
  return p;
}

function applyPrior(board, logits, alpha) {
  const p = softmax9(logits);
  for (let m = 0; m < 9; m++) board[12 + m] = (1 - alpha) * board[12 + m] + alpha * p[m];
  // P(fire) over the whole categorical distribution is blended into prior[9].
  let z = 0;
  for (const v of logits) z += Math.exp(v - logits[0]);
  let fire = 0;
  for (let i = 1; i < 18; i += 2) fire += Math.exp(logits[i] - logits[0]) / z;
  board[21] = (1 - alpha) * board[21] + alpha * fire;
}

// Same fixed-work stages as infinity-arena fixedChoice, optionally adding a
// neural policy logit prior to the search rating of each root action.
function biasedChoice(planner, board, warm, o, logits) {
  const started = performance.now();
  planner.load(board, o.params, warm);
  if (!board[25] || (!board[31] && !board[7])) return { action: 8, nodes: 0, ms: 0 };
  const actions = legal(board);
  const defs = [...STAGES.filter((n) => n < o.depth), o.depth];
  let record, nodes = 0;
  for (const d of defs) {
    let best = null, total = 0;
    for (const a of actions) {
      const r = planner.search(a, d, o.width);
      total += r[3];
      if (logits && o.selfBeta) r[1] += o.selfBeta * logits[a];
      if (!best || r[1] > best[1] || (r[1] === best[1] && r[0] < best[0])) best = r;
    }
    record = best;
    nodes = total;
  }
  return record ? { action: record[0], record, nodes, ms: performance.now() - started }
    : { action: 8, nodes: 0, ms: performance.now() - started };
}

async function runGames(o) {
  const { instance: { exports: w } } = await WebAssembly.instantiate(wasmBytes);
  const policy = policyFor(o.opponent);
  const selfPolicy = o.selfPolicy === "none" ? null : policyFor(o.selfPolicy);
  const planner = new Planner(w);
  try {
    for (const [seed, seat] of o.games) {
      const m = new Match(w, { seed, seat, opponent: o.opponent, adaptive: true, record: false }, null);
      try {
        while (!m.winner) {
          const board = m.board().slice();
          // The opponent acts from the same pre-input snapshot; its action is
          // deterministic argmax, and its full softmax is a movement prior.
          const info = readObservation(w, m.handle, 1 - seat);
          const logits = policy.logits(info.observation, info.mask, info.dodge);
          let oppAction = 0;
          for (let i = 1; i < 18; i++) if (logits[i] > logits[oppAction]) oppAction = i;
          if (o.hard) {
            // Exact one-step opponent conditioning: this opponent is a
            // deterministic policy, so its argmax action is known before our
            // planner runs. With probability-calibrated threat weights a
            // one-hot prior truly removes the other eight hypotheses.
            for (let i = 0; i < 10; i++) board[12 + i] = 0;
            board[12 + (oppAction >> 1)] = 1;
            board[21] = oppAction & 1;
          } else if (o.alpha > 0) applyPrior(board, logits, o.alpha);
          let selfLogits = null;
          if (selfPolicy) {
            const mine = readObservation(w, m.handle, seat);
            selfLogits = selfPolicy.logits(mine.observation, mine.mask, mine.dodge);
          }
          const choice = biasedChoice(planner, board, m.warm, o, selfLogits);
          m.step(choice, oppAction);
          if (m.frames > 910) throw Error("settlement did not end");
        }
        parentPort.postMessage(m.result());
      } finally { m.close(); }
    }
  } finally { planner.close(); }
}

function args() {
  const { values: a } = parseArgs({ options: {
    opponent: { type: "string", default: "anchor_v3" }, seed: { type: "string", default: "740000" },
    maps: { type: "string", default: "8" }, threads: { type: "string", default: "12" },
    depth: { type: "string", default: "96" }, width: { type: "string", default: "3" },
    alpha: { type: "string", default: "1" }, hard: { type: "boolean", default: false },
    params: { type: "string", default: PARAMS.join(",") },
    selfPolicy: { type: "string", default: "none" }, selfBeta: { type: "string", default: "0" },
    seat: { type: "string", default: "both" }, quiet: { type: "boolean", default: false },
    dir: { type: "string", default: "outputs/infinity/challenge/oracle-prior" },
  } });
  if (!OPPONENTS.has(a.opponent)) throw Error("oracle opponent must be hybrid-family");
  for (const k of ["seed", "maps", "threads", "depth", "width"])
    if (!Number.isInteger(+a[k]) || +a[k] < 1) throw Error("Invalid " + k);
  for (const k of ["seed", "maps", "threads", "depth", "width"]) a[k] = +a[k];
  a.alpha = +a.alpha;
  if (!(a.alpha >= 0 && a.alpha <= 1)) throw Error("alpha must be 0..1");
  a.selfBeta = +a.selfBeta;
  if (!["none", ...OPPONENTS].includes(a.selfPolicy)) throw Error("Invalid self policy");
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
    const worker = new Worker(new URL(import.meta.url), { workerData: { oracle: true, opts } });
    worker.on("message", (r) => { results.push(r); if (!options.quiet) console.log(results.length, r.seed, r.seat, r.outcome); });
    worker.on("error", rej);
    worker.on("exit", (code) => code === 0 ? res() : rej(Error("Worker exited " + code)));
  })));
  results.sort((a, b) => a.seed - b.seed || a.seat - b.seat);
  const summary = summarise(results);
  const batch = { mode: "development-oracle-prior", version: VERSION, options, summary,
    seconds: (performance.now() - started) / 1000, results };
  saveJSON(resolve(options.dir, "summary.json"), batch);
  console.log(JSON.stringify({ ...summary, seconds: batch.seconds }));
  return batch;
}

if (!isMainThread && workerData?.oracle) await runGames(workerData.opts);
else if (isMainThread) await runBatch(args());
