import {observe} from "../viewer/src/infinity.js";
import {render,MATCH_FRAMES} from "../viewer/src/infinity-match.js";

// kf_clone disables the two control slots. Re-enable them before committing
// input, or the engine clears both sets of keys at the next step.
export function fork(w,h) {
  const c=w.kf_clone(h);
  if(!c)throw Error("Could not clone training position");
  w.kf_set_mpc_enabled(c,0,1);w.kf_set_mpc_enabled(c,1,1);
  return c;
}
export const boards=(w,h)=>[observe(w,h,0),observe(w,h,1)];
export function advance(w,h,a,b) {
  w.kf_set_hybrid_action(h,0,a);w.kf_set_hybrid_action(h,1,b);
  return w.kf_step(h);
}
export function adjudicate(w,h,flags,t){
  if(flags&64) {
    const v=render(w,h)[15];
    return v===0||v===1?v:2;
  }
  return t===MATCH_FRAMES&&render(w,h)[12]===2?3:-1;
}
export function relative(outcome,side){
  return outcome<2?(outcome^side):outcome;
}
export function replay(w,game,{before,after}={}) {
  const {seed,n,actions,outcome,first}=game;
  const h=w.kf_new(seed,0);
  let result=-1,hit=0;
  try {
    for(let t=0;t<n;t++){
      if(result!==-1)throw Error("Controls after settlement");
      const b=boards(w,h);
      const a=[actions[2*t],actions[2*t+1]];
      if(!hit&&before)before(h,b,t,a);
      const flags=advance(w,h,...a);
      if(flags&16&&!hit)hit=t+1;
      result=adjudicate(w,h,flags,t+1);
      if(after)after(h,t,flags,b,a);
    }
    if(result!==outcome||hit!==first)throw Error("Adjudication differs for "+seed);
  } finally {w.kf_free(h);}
}
