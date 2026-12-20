// Challenger Infinity vs a baseline Infinity (both seats, pre-input snapshots).
// Development / fixed-work harness: the same search budget is spent on every
// decision, independent of wall clock. Used to judge whether scaled search
// alone can beat the shipped Infinity controller.
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { Worker, isMainThread, parentPort, workerData } from "node:worker_threads";
import { parseArgs } from "node:util";
import { Planner, PARAMS, STAGES, VERSION, bestOf, legal, observe, warmPlan } from "../viewer/src/infinity.js";
import { Match, summarise } from "../viewer/src/infinity-match.js";
import { fixedChoice, saveJSON } from "./infinity-arena.mjs";

const wasmBytes = readFileSync(new URL("../viewer/kf_infinity.wasm", import.meta.url));

// Same semantics as infinity-arena fixedChoice (kept local so both seats can
// share one live handle while each keeps its own Planner / warm array).
function choice(planner, board, warm, o) {
  planner.load(board, o.params, warm);
  if (!board[25] || (!board[31] && !board[7])) return { action: 8, nodes: 0, ms: 0 };
  const actions = legal(board);
  const defs = [...STAGES.filter((n) => n < o.depth), o.depth];
  let record;
  const started = performance.now();
  let nodes = 0;
  for (const d of defs) {
    let best;
    let total = 0;
    for (const a of actions) {
      const r = planner.search(a, d, o.width);
      total += r[3];
      if (!best || r[1] > best[1] || (r[1] === best[1] && r[0] < best[0])) best = r;
    }
    record = best;
    nodes = total;
  }
  if (!record) return { action: 8, nodes: 0, ms: 0 };
  return { action: record[0], record, nodes, ms: performance.now() - started };
}

async function runGames(o) {
  const { instance: { exports: w } } = await WebAssembly.instantiate(wasmBytes);
  let wOld = w;
  if (o.owasm) {
    const { instance: { exports: ex } } = await WebAssembly.instantiate(readFileSync(o.owasm));
    wOld = ex;
  }
  const me = new Planner(w), them = new Planner(wOld);
  try {
    for (const [seed, seat] of o.games) {
      // opponent:'anchor_v3' only sets the seed/mask; local .step() never calls
      // Match.opponentAction, both actions are produced right here.
      const m = new Match(w, { seed, seat, opponent: "anchor_v3", record: false, adaptive: true, seatAware: true }, null);
      let warmMe = [], warmThem = [];
      const other = 1 - seat;
      try {
        while (!m.winner) {
          const boardMe = m.board();
          const boardThem = observe(w, m.handle, other, true);
          const cThem = choice(them, boardThem, warmThem, o.opponent);
          if (o.oracle) {
            // Treat the known deterministic opponent as an exact one-step
            // policy model: ahead of planning, replace Infinity's movement
            // prior with the movement the opponent is about to take.
            for (let i = 0; i < 9; i++) boardMe[12 + i] = 0;
            boardMe[12 + (cThem.action >> 1)] = 1;
            boardMe[21] = cThem.action & 1;
          }
          const cMe = choice(me, boardMe, warmMe, o);
          warmMe = warmPlan(cMe.record);
          warmThem = warmPlan(cThem.record);
          m.step(cMe, cThem.action);
          if (m.frames > o.maxFrames + 160) throw Error("settlement did not end");
        }
        const r = m.result();
        parentPort.postMessage(r);
      } finally { m.close(); }
    }
  } finally { me.close(); them.close(); }
}

function args() {
  const { values: a } = parseArgs({ options: {
    seed: { type: "string", default: "720000" }, maps: { type: "string", default: "8" },
    threads: { type: "string", default: "12" }, depth: { type: "string", default: "192" },
    width: { type: "string", default: "12" }, odepth: { type: "string", default: "96" },
    owidth: { type: "string", default: "3" }, params: { type: "string", default: PARAMS.join(",") },
    seat: { type: "string", default: "both" }, quiet: { type: "boolean", default: false },
    oracle: { type: "boolean", default: false },
    owasm: { type: "string", default: "" },
    dir: { type: "string", default: "outputs/infinity/challenge/selfplay" },
  } });
  for (const k of ["seed", "maps", "threads", "depth", "width", "odepth", "owidth"])
    if (!Number.isInteger(+a[k]) || +a[k] < 1) throw Error("Invalid " + k);
  for (const k of ["seed", "maps", "threads", "depth", "width", "odepth", "owidth"]) a[k] = +a[k];
  if (a.width > 64 || a.owidth > 64 || a.depth > 192 || a.odepth > 192) throw Error("Out of range");
  if (!["both", "0", "1"].includes(a.seat)) throw Error("Invalid seat");
  return { ...a, params: a.params.split(",").map(Number), opponent: { depth: a.odepth, width: a.owidth, params: [...PARAMS] }, maxFrames: 750 };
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
    const worker = new Worker(new URL(import.meta.url), { workerData: { selfplay: true, opts } });
    worker.on("message", (r) => {
      results.push(r);
      if (!options.quiet) console.log(results.length, r.seed, r.seat, r.outcome, r.firstFrame, r.shots.join("/"), r.ms.map(x => x.toFixed(1)).join("/"));
    });
    worker.on("error", rej);
    worker.on("exit", (code) => code === 0 ? res() : rej(Error("Worker exited " + code)));
  })));
  results.sort((a, b) => a.seed - b.seed || a.seat - b.seat);
  const summary = summarise(results);
  const batch = { mode: "development-selfplay", version: VERSION, options, summary, seconds: (performance.now() - started) / 1000, results };
  saveJSON(resolve(options.dir, "summary.json"), batch);
  console.log(JSON.stringify({ ...summary, seconds: batch.seconds }));
  return batch;
}

if (!isMainThread && workerData?.selfplay) await runGames(workerData.opts);
else if (isMainThread) await runBatch(args());
