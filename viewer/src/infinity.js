// Shared by the browser scheduler, browser workers and the headless arena.
// Public snapshots are always copied. A typed view into growing Wasm memory
// must never escape a call or survive a transfer to another worker.
export const VERSION = "Infinity 1.0";
// Fixed, reviewed coefficients. Suggestion runs never edit this file.
export const PARAMS = Object.freeze([1, 1.15, 1.45, 1]);
export const STEP_MS = 40;
export const STAGES = [12, 24, 48, 96];
export const CONTROL_OFFSET = 58;
export const ACTIONS = [14, 15, 12, 13, 16, 17, 2, 3, 0, 1, 4, 5, 8, 9, 6, 7, 10, 11];

export function observe(wasm, handle, seat, adaptive = true) {
  const ptr = wasm.kf_infinity_view(handle, seat, Number(adaptive));
  return new Float64Array(wasm.memory.buffer, ptr, wasm.kf_infinity_view_len(handle)).slice();
}

export class Planner {
  constructor(wasm) {
    this.wasm = wasm;
    this.p = wasm.inf_new();
    this.size = wasm.inf_record_len();
  }
  load(board, params = PARAMS, warm = []) {
    if (board.length > 384 || params.length !== 4 || warm.length > 192) throw Error("Invalid planner input");
    const w = this.wasm;
    const ptr = w.inf_input(this.p);
    const dst = new Float64Array(w.memory.buffer, ptr, board.length + 4 + warm.length);
    dst.set(board);
    dst.set(params, board.length);
    dst.set(warm, board.length + 4);
    if (!w.inf_load(this.p, board.length, warm.length)) throw Error("Bad public board");
    this.board = board;
  }
  search(action, depth, width) {
    const ptr = this.wasm.inf_search(this.p, action, depth, width);
    return new Float64Array(this.wasm.memory.buffer, ptr, this.size).slice();
  }
  fallback() { return this.wasm.inf_fallback(this.p); }
  trace() {
    const w = this.wasm;
    const ptr = w.inf_trace(this.p);
    return new Float64Array(w.memory.buffer, ptr, w.inf_trace_len(this.p)).slice();
  }
  close() {
    if (this.p) this.wasm.inf_free(this.p);
    this.p = 0;
  }
}

export function legal(board) {
  return board[27] && board[31] ? ACTIONS : ACTIONS.filter((a) => !(a & 1));
}

export function warmPlan(r) {
  return r ? r.slice(CONTROL_OFFSET + 1, CONTROL_OFFSET + r[2]) : [];
}

export function bestOf(records) {
  let best;
  for (const r of records) {
    if (!r || !Number.isFinite(r[1])) continue;
    if (!best || r[1] > best[1] || (r[1] === best[1] && r[0] < best[0])) best = r;
  }
  return best;
}

export function diagnostic(r, nodes, ms, fallback = false) {
  if (!r) return { depth: 0, nodes, ms, fallback };
  return {
    depth: r[2], nodes, ms, fallback, chance: r[5], risk: r[6],
    clearance: r[7], value: r[1], route: Array.from(r.slice(10, 10 + r[9] * 2)),
  };
}
