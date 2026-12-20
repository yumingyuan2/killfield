import {readFileSync} from "node:fs";
import assert from "node:assert/strict";
import {Rollout} from "../viewer/src/infinity-g2-physics.js";
import {observe} from "../viewer/src/infinity.js";

const moduleFor=path=>new WebAssembly.Module(readFileSync(path));
const sim=new Rollout(moduleFor(process.argv[2]||"viewer/assets/infinity_g2_tree.wasm"));
const w=new WebAssembly.Instance(moduleFor("viewer/kf_infinity.wasm")).exports;
let total=0,hits=0,bounces=0;
function compare(a,b,where) {
  for(const i of [1,2,3,4,7,22,23,24,25,26,27,28,29,30,31,32])
    assert.equal(a[i],b[i],where+" field "+i+" "+[a[i],b[i]]);
  // Bullet IDs are arbitrary. A simultaneous pair may be inserted in the
  // opposite order when using seat 1 as the observer.
  const bullets=v=>Array.from({length:v[7]},(_,j)=>[...v.slice(35+10*j,44+10*j)]).sort();
  assert.deepEqual(bullets(a),bullets(b),where);
}
for(let seed=9040000;seed<9040100;seed++){
  const h=w.kf_new(seed,0);
  const rng=()=>((x=(Math.imul(x,1664525)+1013904223)>>>0)/4294967296);
  let x=seed;
  for(let i=0;i<150;i++) {
    const bs=[observe(w,h,0),observe(w,h,1)];
    const actions=bs.map(b=>2*Math.floor(rng()*9)+Number(b[27]&&rng()<.14));
    const next=bs.map((b,j)=>sim.step(b,actions[j],actions[1-j]));
    actions.forEach((a,j)=>w.kf_set_hybrid_action(h,j,a));
    const flags=w.kf_step(h);
    for(let j=0;j<2;j++) {
      const actual=observe(w,h,j);
      compare(next[j],actual,[seed,i,j].join("/"));
      total++;
      for(let k=0;k<actual[7];k++)bounces+=actual[41+k*10];
    }
    if(flags&16){hits++;break;}
  }
  w.kf_free(h);
}
console.log({total,hits,bounces});
sim.close();
