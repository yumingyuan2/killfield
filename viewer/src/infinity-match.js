// One unranked exhibition. Both players commit from the same pre-input
// position, including when the planner is in the right-hand seat.
import { readObservation } from "./ranked.js";
import { observe, warmPlan, diagnostic } from "./infinity.js";

export const MATCH_FRAMES = 750;
export const FORMAT = "killfield-infinity-v1";

export function render(wasm, handle) {
  const p = wasm.kf_render_ptr(handle);
  return new Float32Array(wasm.memory.buffer, p, wasm.kf_render_len(handle));
}

export function decide(w, h, seat, policy) {
  const { observation, mask, dodge } = readObservation(w, h, seat);
  return policy.act(observation, mask, dodge);
}

export function createOpponent(w, h, opponent, seat) {
  if (opponent === "killfield") w.kf_attach_mpc(h, seat, seat ? 11 : 7, 512, 1);
}

function median(xs, p) {
  return xs[Math.min(xs.length - 1, Math.floor(p * xs.length))] ?? 0;
}

export class Match {
  constructor(wasm, options, policy) {
    const { seed, seat = 0, opponent = "anchor_v3", adaptive = true, mode = "dev" } = options;
    this.w = wasm;
    this.policy = policy;
    this.seat = seat;
    this.opp = 1 - seat;
    this.handle = wasm.kf_new(seed, opponent === "laika" ? 1 << this.opp : 0);
    createOpponent(wasm, this.handle, opponent, this.opp);
    this.adaptive = adaptive;
    this.warm = [];
    this.frames = 0;
    this.log = { format: FORMAT, seed, seat, opponent, mode, adaptive, actions: [], diagnostics: [] };
    this.options = options;
    this.shots = [0, 0];
    this.times = [];
    this.stalled = this.streak = this.wasted = 0;
    this.first = null;
    this.firstFrame = 0;
    this.killer = null;
    this.winner = null;
    this.depths = {};
    this.missed = 0;
  }
  board() {
    this.view = observe(this.w, this.handle, this.seat, this.adaptive);
    return this.view;
  }
  opponentAction() {
    return this.policy ? decide(this.w, this.handle, this.opp, this.policy) : -1;
  }
  step(choice, oppAction) {
    const { w, handle: h, seat, opp, view: b } = this;
    const { action, record, nodes, ms, fallback = false } = choice;
    this.warm = warmPlan(record);
    const actions = seat === 0 ? [action, oppAction] : [oppAction, action];
    if (oppAction >= 0) w.kf_set_hybrid_action(h, opp, oppAction);
    w.kf_set_hybrid_action(h, seat, action);
    const flags = w.kf_step(h);
    const buf = render(w, h);
    this.frames += 1;
    if (this.options.record) {
      this.log.actions.push(actions);
      const info = diagnostic(record, nodes, ms, fallback);
      if (choice.guide) info.guide = choice.guide;
      this.log.diagnostics.push(info);
    }
    if (b[25]) {
      this.times.push(ms);
      if (fallback) this.missed += 1;
      const depth = record?.[2] ?? 0;
      this.depths[depth] = (this.depths[depth] ?? 0) + 1;
      if (flags & 2) {
        this.shots[0] = w.kf_infinity_shots(h,seat);
        this.shots[1] = w.kf_infinity_shots(h,opp);
      }
      if (b[31] && b[8] >= 10) this.stalled += 1;
      if (b[31] && !b[26]) this.wasted += 1;
    }
    if ((flags & 16) && this.first === null) {
      this.firstFrame = this.frames;
      this.first = !buf[12] ? "double" : buf[138 + buf[5] * 4 + seat * 6 + 3] ? "win" : "loss";
      if (w.kf_infinity_hits) this.killer = w.kf_infinity_hits(h);
    }
    if (flags & 64) this.winner = buf[15] === seat ? "win" : buf[15] === opp ? "loss" : "double";
    if (this.frames >= MATCH_FRAMES && buf[12] === 2) this.winner = "timeout";
    if (this.frames > MATCH_FRAMES + 160 && !this.winner) throw Error("Settlement did not end");
    return { flags, buf, done: this.winner !== null };
  }
  result() {
    const t = this.times.slice().sort((a, b) => a - b);
    return {
      seed: this.log.seed, seat: this.seat, outcome: this.winner, first: this.first,
      firstFrame: this.firstFrame, frames: this.frames, killer: this.killer, shots: this.shots,
      emptyFrames: this.wasted, stallFrames: this.stalled, decisions: t.length,
      ms: [median(t, .5), median(t, .95), median(t, .99), t.at(-1) ?? 0],
      fallback: this.missed, depths: this.depths,
    };
  }
  close() {
    if (this.handle) this.w.kf_free(this.handle);
    this.handle = 0;
  }
}

export function summarise(results) {
  const counts = { win: 0, loss: 0, double: 0, timeout: 0 };
  const stats = { first: 0, firstLoss: 0, shots: 0, enemyShots: 0, fallback: 0, frames: 0,
    firstFrames: 0, decisions: 0, emptyFrames: 0, stallFrames: 0, selfKill: 0 };
  const totals = {};
  for (const r of results) {
    counts[r.outcome] += 1;
    stats.first += Number(r.first === "win");
    stats.firstLoss += Number(r.first === "loss");
    stats.selfKill += Number(!!(r.killer & (1 << (r.seat * 3))));
    stats.shots += r.shots[0];
    stats.enemyShots += r.shots[1];
    for (const key of ["fallback", "frames", "decisions", "emptyFrames", "stallFrames"]) stats[key] += r[key];
    stats.firstFrames += r.firstFrame || MATCH_FRAMES;
    for (const [d, n] of Object.entries(r.depths)) totals[d] = (totals[d] ?? 0) + n;
  }
  const total = results.length;
  return { total, ...counts, winRate: counts.win / total, ...stats, depths: totals };
}
