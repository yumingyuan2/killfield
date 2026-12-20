// Katarun Phase 1: action-conditioned Q counterfactual data.
// At sampled v2e game states, for every legal action a: clone the handle,
// apply (a, exact opponent HybridPolicy argmax), continue with shallow v2e
// for us and exact opponent policy for them for rolloutH frames, then use the
// terminal result or the linear state critic as the return. Output is
// (obs 1028, mask 10, legal bits, Q[18]) per sampled state.
import { readFileSync, writeFileSync, mkdirSync } from "node:fs";
import { resolve } from "node:path";
import { Worker, isMainThread, parentPort, workerData } from "node:worker_threads";
import { parseArgs } from "node:util";
import { Planner, PARAMS, observe, legal, warmPlan } from "../viewer/src/infinity.js";
import { readObservation } from "../viewer/src/ranked.js";
import { Match } from "../viewer/src/infinity-match.js";
import { fixedChoice, policyFor, saveJSON } from "./infinity-arena.mjs";

const wasmBytes = readFileSync(new URL("../viewer/kf_infinity.wasm", import.meta.url));
const CRITIC = JSON.parse(readFileSync(new URL("../outputs/infinity/challenge/critic-small/small_values.json", import.meta.url), "utf8")).linear;

// kf_clone has agent_enabled=false, which makes kf_step clear hybrid controls.
// Re-enable the flag on the clone (no agent attached) so the simulated action applies.
function activeClone(w, h) {
  const c = w.kf_clone(h);
  w.kf_set_mpc_enabled(c, 0, 1);
  w.kf_set_mpc_enabled(c, 1, 1);
  return c;
}

function terminal(board) {
  const me = board[25] > 0.5, them = board[31] > 0.5;
  if (me && !them) return 1;
  if (!me && them) return -1;
  if (!me && !them) return 0; // V = P(win)-P(loss): double/timeout are 0
  return null;
}
function critic(obs) {
  let s = CRITIC.b;
  for (let i = 0; i < 1028; i++) s += CRITIC.w[i] * obs[i];
  return Math.max(-1, Math.min(1, s));
}

function qRollout(w, planner, policy, handle, seat, action, oppAction, o) {
  const hc = activeClone(w, handle);
  try {
    w.kf_set_hybrid_action(hc, seat, action);
    w.kf_set_hybrid_action(hc, 1 - seat, oppAction);
    w.kf_step(hc);
    let b = observe(w, hc, seat, true);
    let tv = terminal(b);
    if (tv !== null) return tv;
    const shallow = { params: o.params, depth: o.contDepth, width: o.contWidth };
    for (let t = 1; t < o.rolloutH; t++) {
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
      tv = terminal(b);
      if (tv !== null) return tv;
    }
    const info = readObservation(w, hc, seat);
    return critic(info.observation);
  } finally { w.kf_free(hc); }
}

async function runGames(o) {
  const { instance: { exports: w } } = await WebAssembly.instantiate(wasmBytes);
  const policy = policyFor(o.opponent);
  const planner = new Planner(w);
  const obsList = [], maskList = [], qList = [], legalList = [], gidList = [];
  let games = 0;
  try {
    for (const [seed, seat] of o.games) {
      const m = new Match(w, { seed, seat, opponent: o.opponent, adaptive: true, record: false }, null);
      let warm = [];
      const gid = games++;
      try {
        while (!m.winner) {
          const board = m.board();
          const choice = fixedChoice(planner, board, warm, o);
          const oppAction = (() => {
            const info = readObservation(w, m.handle, 1 - seat);
            const lg = policy.logits(info.observation, info.mask, info.dodge);
            let a = 0; for (let i = 1; i < 18; i++) if (lg[i] > lg[a]) a = i; return a;
          })();
          if (m.frames % o.stride === 0 && board[25] > 0.5 && board[31] > 0.5) {
            const info = readObservation(w, m.handle, seat);
            // wasm memory may grow during the rollouts below; copy views now.
            const savedObs = info.observation.slice(0, 1028);
            const savedMask = Uint8Array.from(info.mask, Number);
            const acts = legal(board);
            const mask = new Uint32Array(1); mask[0] = 0;
            const q = new Float32Array(18).fill(-9);
            for (const a of acts) {
              mask[0] |= (1 << a);
              q[a] = qRollout(w, planner, policy, m.handle, seat, a, oppAction, o);
            }
            obsList.push(savedObs);
            maskList.push(savedMask);
            qList.push(q); legalList.push(mask[0]); gidList.push(gid);
          }
          warm = warmPlan(choice.record);
          m.step(choice, oppAction);
          if (m.frames > 910) throw Error("settlement did not end");
        }
      } finally { m.close(); }
    }
  } finally { planner.close(); }
  const n = qList.length;
  mkdirSync(o.dir, { recursive: true });
  const pre = resolve(o.dir, "w" + o.wid);
  const obs = new Float32Array(n * 1028); for (let i = 0; i < n; i++) obs.set(obsList[i], i * 1028);
  writeFileSync(pre + "_obs.f32", Buffer.from(obs.buffer));
  const mask = new Uint8Array(n * 10); for (let i = 0; i < n; i++) mask.set(maskList[i], i * 10);
  writeFileSync(pre + "_mask.u8", Buffer.from(mask.buffer));
  writeFileSync(pre + "_q.f32", Buffer.from(new Float32Array(n * 18).map((_, i) => qList[Math.floor(i / 18)][i % 18]).buffer));
  writeFileSync(pre + "_legal.u32", Buffer.from(Uint32Array.from(legalList).buffer));
  writeFileSync(pre + "_gid.u32", Buffer.from(Uint32Array.from(gidList).buffer));
  saveJSON(pre + "_meta.json", { rows: n, games, opponent: o.opponent, seed: o.seed, stride: o.stride,
    rolloutH: o.rolloutH, contDepth: o.contDepth, contWidth: o.contWidth });
  parentPort.postMessage({ wid: o.wid, rows: n, games });
}

function args() {
  const { values: a } = parseArgs({ options: {
    opponent: { type: "string", default: "hybrid_night2" }, seed: { type: "string", default: "950000" },
    maps: { type: "string", default: "4" }, threads: { type: "string", default: "8" },
    stride: { type: "string", default: "16" }, depth: { type: "string", default: "96" },
    width: { type: "string", default: "3" }, params: { type: "string", default: PARAMS.join(",") },
    rolloutH: { type: "string", default: "16" }, contDepth: { type: "string", default: "24" },
    contWidth: { type: "string", default: "1" }, dir: { type: "string", default: "outputs/infinity/katarun/qdata/night2" },
  } });
  for (const k of ["seed", "maps", "threads", "stride", "depth", "width", "rolloutH", "contDepth", "contWidth"])
    if (!Number.isInteger(+a[k]) || +a[k] < 1) throw Error("Invalid " + k);
  for (const k of ["seed", "maps", "threads", "stride", "depth", "width", "rolloutH", "contDepth", "contWidth"]) a[k] = +a[k];
  return { ...a, params: a.params.split(",").map(Number) };
}

if (!isMainThread && workerData?.qdata) await runGames(workerData.opts);
else if (isMainThread) {
  const o = args(); mkdirSync(o.dir, { recursive: true });
  const games = [];
  for (let i = 0; i < o.maps; i++) for (const s of [0, 1]) games.push([(o.seed + i) >>> 0, s]);
  const n = Math.min(o.threads, games.length), per = Math.ceil(games.length / n);
  const started = performance.now();
  await Promise.all(Array.from({ length: n }, (_, i) => new Promise((res, rej) => {
    const mine = games.slice(i * per, (i + 1) * per);
    if (!mine.length) return res();
    const w = new Worker(new URL(import.meta.url), { workerData: { qdata: true, opts: { ...o, wid: i, games: mine } } });
    w.on("message", r => { console.log("worker", r.wid, "rows", r.rows); res(); });
    w.on("error", rej);
    w.on("exit", c => c === 0 ? null : rej(Error("worker exit " + c)));
  })));
  console.log("done", ((performance.now() - started) / 1000).toFixed(1), "s");
}
