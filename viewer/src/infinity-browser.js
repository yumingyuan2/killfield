// Browser-only audit runner. Use the very same Web Workers, simultaneous
// observations, 40 ms tickets and physics clock used for live Watch matches.
import { Match, MATCH_FRAMES } from "./infinity-match.js";
import { PhysicsClock } from "./infinity-view.js";
import { RealTimeSeat, clock } from "./infinity-runtime.js";
import { VERSION, PARAMS, STAGES } from "./infinity.js";
import { GUIDE_ID } from "./infinity-guide.js";
import { G2_ID } from "./infinity-g2.js";

export function playTimedGame(pool, options, policy, { open, update, guide }) {
  const { seed, seat, opponent, mode = "web", adaptive = true } = options;
  if (!Number.isInteger(seed) || seed < 0 || seed > 0xffffffff || ![0,1].includes(seat) ||
      !["web","native"].includes(mode) ||
      !["anchor_v3","hybrid","hybrid_night2","laika","killfield"].includes(opponent) ||
      (!policy && !["laika","killfield"].includes(opponent))) throw Error("Invalid or unavailable opponent");
  if (!pool.workers.length) throw Error("No active browser workers");
  const game = new Match(pool.wasm, { seed, seat, opponent, mode, adaptive, record:true }, policy);
  const pilot = new RealTimeSeat(pool, { seat, native:mode==="native", guide, frameLimit:MATCH_FRAMES });
  const timer = new PhysicsClock();
  let oppAction, start, timing;
  let misses = 0, maxLag = 0, stalls = 0, maxOpponentMs = 0, lateOpponent = 0;
  let searches=0, reduced=0, emergency=0;
  open(game);
  return new Promise((resolve,reject) => {
    const fail = error => {
      timer.stop();
      pilot.close();
      reject(error);
    };
    start = clock();
    timer.start(due => {
      try {
        const began = clock();
        const board = game.board();
        pilot.start(board, game.warm, due);
        const before = clock();
        oppAction = game.opponentAction();
        const ready = clock();
        maxOpponentMs = Math.max(maxOpponentMs,ready-before);
        // This measures a main-thread interruption. Both actions still
        // belong to this frame and the game stays in the denominator.
        if (ready >= due && oppAction >= 0) lateOpponent++;
        timing = { budget:due-began, opponentMs:ready-before };
      } catch(error) { fail(error); }
    }, due => {
      try {
        const chosen = pilot.finish();
        const lag = clock() - due;
        if (lag > 40) stalls++;
        maxLag = Math.max(maxLag,lag);
        if (chosen.fallback) misses++;
        if (!chosen.idle) {
          searches++;
          if (chosen.stage && chosen.stage < chosen.target) reduced++;
          if (chosen.emergency) emergency++;
        }
        const {done,buf} = game.step(chosen,oppAction);
        Object.assign(game.log.diagnostics.at(-1),timing,{lag,stage:chosen.stage,emergency:chosen.emergency});
        update(buf,game);
        if (!done) return true;
        const elapsed = clock() - start;
        pilot.close();
        const result = { ...game.result(), elapsed, maxLag, stalls, misses, maxOpponentMs, lateOpponent,
          searches,reduced,emergency };
        resolve({ ...game.log, version:guide?.id??(guide?GUIDE_ID:VERSION), guide:!!guide, g2:guide?.id===G2_ID,
          params:PARAMS, stages:STAGES, width:pilot.width,
          frameMs:40, workers:pool.workers.length, calibration:pool.measurements, result });
        return false;
      } catch(error) { fail(error); return false; }
    }, true);
  });
}
