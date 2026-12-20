// Fixed-work development matches. Production Chrome results are reported by
// the browser arena, never by this faster-than-real-time harness.
import { readFileSync, writeFileSync, mkdirSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { Worker, isMainThread, parentPort, workerData } from "node:worker_threads";
import { parseArgs } from "node:util";
import { HybridPolicy } from "../viewer/src/hybrid.js";
import { createHash } from "node:crypto";
import { GUIDE_ID, InfinityGuide } from "../viewer/src/infinity-guide.js";
import { G2_ID } from "../viewer/src/infinity-g2.js";
import { loadG2 } from "./infinity-g2-train-tree.mjs";
import { Planner, bestOf, legal, PARAMS, STAGES, VERSION } from "../viewer/src/infinity.js";
import { Match, MATCH_FRAMES, summarise } from "../viewer/src/infinity-match.js";

const viewer = new URL("../viewer/", import.meta.url);
const bytes = (asset) => readFileSync(new URL(asset, viewer));

export function loadGuide() {
  const meta = JSON.parse(bytes("assets/" + GUIDE_ID + ".json"));
  const data = bytes("assets/" + GUIDE_ID + ".bin");
  if (createHash("sha256").update(data).digest("hex") !== meta.sha256) throw Error("Guide checksum mismatch");
  return new InfinityGuide(meta, new Float32Array(data.buffer, data.byteOffset, data.length / 4));
}

export function policyFor(name) {
  if (["laika", "killfield"].includes(name)) return null;
  if (!["anchor_v3", "hybrid", "hybrid_night2", "challenge_u38"].includes(name)) throw Error("Invalid opponent");
  const m = JSON.parse(bytes("assets/" + name + ".json"));
  const b = bytes("assets/" + name + ".bin");
  return new HybridPolicy(m, new Float32Array(b.buffer, b.byteOffset, b.length / 4));
}

export function fixedChoice(planner, board, warm, opts) {
  const start = performance.now();
  const advice = opts.model?.advise(board, opts.params, {frameLimit:MATCH_FRAMES});
  planner.load(advice?.board ?? board, advice?.params ?? opts.params, warm);
  if (!board[25] || (!board[31] && !board[7])) return { action: 8, nodes: 0, ms: 0 };
  const actions = legal(board);
  let candidates;
  for (const d of [...STAGES.filter((n) => n < opts.depth), opts.depth]) {
    candidates = actions.map((a) => planner.search(a, d, opts.width));
  }
  const record = opts.model?.select?.(candidates, advice) ?? bestOf(candidates);
  return { action: record[0], record, nodes: candidates.reduce((n, r) => n + r[3], 0),
    ms: performance.now() - start, guide: advice?.guide };
}

export function saveJSON(file, data) {
  mkdirSync(dirname(file), { recursive: true });
  writeFileSync(file, JSON.stringify(data) + "\n");
}

async function runGames(opts) {
  const { instance: { exports: w } } = await WebAssembly.instantiate(workerData.wasm);
  const enemy = policyFor(opts.opponent);
  if (opts.g2) opts.model = loadG2();
  else if (opts.guide) opts.model = loadGuide();
  const planner = new Planner(w);
  for (const [seed, seat] of opts.games) {
    const match = new Match(w, { ...opts, seed, seat }, enemy);
    try {
      do {
        const board = match.board();
        const choice = fixedChoice(planner, board, match.warm, opts);
        match.step(choice, match.opponentAction());
      } while (!match.winner);
      const r = match.result();
      if (opts.record) saveJSON(resolve(opts.dir, seed + "-" + seat + ".json"), {
        ...match.log, result: r, version: opts.g2 ? G2_ID : opts.guide ? GUIDE_ID : VERSION,
        depth: opts.depth, width: opts.width, params: opts.params,
      });
      parentPort.postMessage(r);
    } finally {
      match.close();
    }
  }
  planner.close();
}

export function args() {
  const { values: a } = parseArgs({ options: {
    seed: { type: "string", default: "420000" }, maps: { type: "string", default: "10" },
    threads: { type: "string", default: "8" }, opponent: { type: "string", default: "anchor_v3" },
    width: { type: "string", default: "2" }, depth: { type: "string", default: "24" },
    seat: { type: "string", default: "both" }, record: { type: "boolean", default: false },
    guide: { type: "boolean", default: false },
    g2: { type: "boolean", default: false },
    fixed: { type: "boolean", default: false }, quiet: { type: "boolean", default: false },
    params: { type: "string", default: PARAMS.join(",") }, dir: { type: "string", default: "outputs/infinity/dev" },
  } });
  const params = a.params.split(",").map(Number);
  if(a.g2 && a.guide) throw Error("Choose either --guide (G1) or --g2");
  for (const [key, min, max] of [["seed",0,4294967295],["maps",1,10000],["depth",1,192],["width",1,64],["threads",1,32]]) {
    if (!Number.isInteger(+a[key]) || +a[key] < min || +a[key] > max) throw Error("Invalid " + key);
    a[key] = +a[key];
  }
  if (!["both","0","1"].includes(a.seat) || params.length !== 4 || params.some((x) => !(x >= .1 && x <= 4))) {
    throw Error("Invalid seat or parameters");
  }
  return { ...a, params, adaptive: !a.fixed };
}

export async function runBatch(options, wasm = bytes("kf_infinity.wasm")) {
  const start = performance.now();
  const games = [];
  for (let i = 0; i < options.maps; i++) {
    for (const seat of options.seat === "both" ? [0, 1] : [+options.seat]) {
      games.push([(options.seed + i) >>> 0, seat]);
    }
  }
  const results = [];
  const n = Math.min(options.threads, games.length);
  await Promise.all(Array.from({length:n}, (_, i) => new Promise((res, rej) => {
    const opts = { ...options, games: games.filter((_, j) => j % n === i) };
    const worker = new Worker(new URL(import.meta.url), { workerData: { arena: true, opts, wasm } });
    worker.on("message", (r) => {
      results.push(r);
      if (!opts.quiet) console.log(results.length, r.seed, r.seat, r.outcome, r.firstFrame, r.shots.join("/"),
        "ms", r.ms.map(x=>x.toFixed(1)).join("/"));
    });
    worker.on("error", rej);
    worker.on("exit", (code) => code === 0 ? res() : rej(Error("Worker exited " + code)));
  })));
  results.sort((a,b) => a.seed-b.seed || a.seat-b.seat);
  const summary = summarise(results);
  const batch = { mode: "development", version: options.g2 ? G2_ID : options.guide ? GUIDE_ID : VERSION,
    options, seconds: (performance.now()-start)/1000, summary, results };
  saveJSON(resolve(options.dir, "summary.json"), batch);
  if (!options.silent) console.log(JSON.stringify({ ...summary, seconds: batch.seconds }));
  return batch;
}
if (!isMainThread && workerData?.arena) await runGames(workerData.opts);
else if (isMainThread && process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) await runBatch(args());
