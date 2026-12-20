// G2 teacher tree used during tree-play data collection (completes the file
// referenced by infinity-g2-selfplay.mjs, which was left out when the GPT run
// hit its quota).
//
// For each seat (seen from its own public snapshot) we run a root PUCT over
// legal actions. A simulation chooses our later actions from the policy head
// and the opponent's actions from the reply head, steps the G2 public-state
// simulator, and uses the outcome head (P(win)-P(loss)) as the leaf value.
// The visit distribution is returned as pi for policy distillation.
import { readFileSync } from "node:fs";
import { createHash } from "node:crypto";
import { Rollout, G2_INPUTS } from "../viewer/src/infinity-g2-physics.js";
import { legal } from "../viewer/src/infinity.js";

const ROOT = new URL("../outputs/infinity/g2/", import.meta.url);
const TREE_WASM = new URL("viewer/assets/infinity_g2_tree.wasm", import.meta.url);
const WASM_FALLBACK = new URL("../outputs/infinity/g2/tree.wasm", import.meta.url);

// Tunables (overridable from the environment for cheap smoke runs).
const SIMS = Number(process.env.G2_SIMS || 32);
const HORIZON = Number(process.env.G2_HORIZON || 8);
const PUCT = Number(process.env.G2_PUCT || 1.4);

export function loadG2Model(device) {
  const meta = JSON.parse(readFileSync(new URL("intermediate.json", ROOT), "utf8"));
  const raw = readFileSync(new URL("intermediate.bin", ROOT));
  const sha = createHash("sha256").update(raw).digest("hex");
  if (meta.sha256 && sha !== meta.sha256) throw Error("G2 intermediate weights sha mismatch");
  return { meta, weights: new Float32Array(raw.buffer, raw.byteOffset, raw.byteLength / 4) };
}

export class G2Net {
  constructor(meta, weights) {
    this.shape = meta.shape;
    if (this.shape[0] !== G2_INPUTS) throw Error("G2 input shape mismatch " + this.shape[0] + " vs " + G2_INPUTS);
    let offset = 0;
    this.layers = this.shape.slice(1).map((size, i) => {
      const input = this.shape[i];
      const layer = { input, size, weight: offset, bias: offset + input * size };
      offset += input * size + size;
      return layer;
    });
    if (weights.length !== offset) throw Error("G2 weights length mismatch " + weights.length + " vs " + offset);
    this.weights = weights;
  }
  forward(x) {
    const w = this.weights;
    let a = x;
    for (let li = 0; li < this.layers.length; li++) {
      const { input, size, weight, bias } = this.layers[li];
      const y = new Float32Array(size);
      const last = li === this.layers.length - 1;
      for (let j = 0; j < size; j++) {
        let sum = w[bias + j];
        let k = weight + j * input;
        for (let i = 0; i < input; i++) sum += w[k + i] * a[i];
        y[j] = last ? sum : (sum > 0 ? sum : 0);
      }
      a = y;
    }
    return a;
  }
}

function softmaxMask(logits, offset, maskList, n = 18) {
  let max = -Infinity;
  for (let i = 0; i < n; i++) if (maskList[i]) max = Math.max(max, logits[offset + i]);
  const p = new Float64Array(n);
  let sum = 0;
  for (let i = 0; i < n; i++) if (maskList[i]) { p[i] = Math.exp(logits[offset + i] - max); sum += p[i]; }
  if (sum > 0) for (let i = 0; i < n; i++) p[i] /= sum;
  return p;
}
function valueOf(z) {
  const o = softmaxMask(z, 36, new Array(4).fill(true), 4);
  return o[0] - o[1];
}
function sample(p, rng) {
  let x = rng(), s = 0;
  for (let i = 0; i < p.length; i++) { s += p[i]; if (x < s) return i; }
  return p.length - 1;
}
function legalMask(board) {
  const acts = new Set(legal(board));
  return Array.from({ length: 18 }, (_, i) => acts.has(i));
}
function opponentLegalMask(board) {
  const canFire = board[33] > 0.5 && board[25] > 0.5;
  return Array.from({ length: 18 }, (_, i) => canFire || (i % 2 === 0));
}

export function trainingTree(w, guide, workerData) {
  const { meta, weights } = loadG2Model();
  const net = new G2Net(meta, weights);
  const treeModule = new WebAssembly.Module(readFileSync(TREE_WASM));
  const sim = new Rollout(treeModule);
  const evalInput = new Float32Array(G2_INPUTS);
  function evaluate(board) {
    const inp = sim.input(board); // loads board + 36 probes
    evalInput.set(inp);
    return net.forward(evalInput);
  }

  function search(board, rng) {
    const rootZ = evaluate(board);
    const legalMask = legalMask(board);
    const oppMask = opponentLegalMask(board);
    const prior = softmaxMask(rootZ, 0, legalMask);
    const reply = softmaxMask(rootZ, 18, oppMask);
    const actions = [];
    for (let a = 0; a < 18; a++) if (legalMask[a]) actions.push(a);
    const N = new Float64Array(18);
    const W = new Float64Array(18);
    let total = 0;
    let tau = 0;
    const base = new Float64Array(18);
    for (const a of actions) base[a] = prior[a];
    for (let it = 0; it < SIMS; it++) {
      let a = actions[0], best = -Infinity;
      const root = Math.sqrt(total + 1);
      for (const cand of actions) {
        const q = N[cand] ? W[cand] / N[cand] : 0;
        const s = q + PUCT * base[cand] * root / (1 + N[cand]);
        if (s > best) { best = s; a = cand; }
      }
      // One simulation: root action a; opponent action sampled from reply head.
      const oa = sample(reply, rng);
      let b = sim.step(board, a, oa);
      let value = null;
      let t = 1;
      let z = null;
      while (t < HORIZON && b[25] > 0.5 && b[31] > 0.5) {
        z = evaluate(b);
        const lm = legalMask(b), om = opponentLegalMask(b);
        const p = softmaxMask(z, 0, lm);
        const ro = softmaxMask(z, 18, om);
        const act = sample(p, rng);
        const opp = sample(ro, rng);
        b = sim.step(b, act, opp);
        t++;
      }
      if (!(b[25] > 0.5) || !(b[31] > 0.5)) {
        value = b[25] > 0.5 ? 1 : (b[31] > 0.5 ? -1 : 0);
      } else {
        z = evaluate(b);
        value = valueOf(z);
      }
      N[a]++; W[a] += value; total++; tau++;
    }
    const pi = new Float64Array(18);
    let bestA = actions[0];
    for (const a of actions) {
      pi[a] = N[a] / total;
      if (N[a] > N[bestA]) bestA = a;
    }
    return { pi: Array.from(pi), target: bestA, prior };
  }

  return function tree(board, planner, rng, params, warm, side, frame) {
    if (!board[25] || !board[31]) {
      // Settlement (one tank dead) stays with the original fallback rule and
      // does not emit a search policy target.
      if (!board[31] && board[25]) {
        planner.load(board, params, warm);
        return { action: planner.fallback() };
      }
      return { action: 8 };
    }
    const { pi, target } = search(board, rng);
    // Sample the actually played action from the visit distribution; the
    // one-hot target (teacher) is kept separately for the loss.
    let x = rng(), s = 0, action = target;
    for (let i = 0; i < 18; i++) { s += pi[i]; if (x < s) { action = i; break; } }
    return { action, target, pi };
  };
}
