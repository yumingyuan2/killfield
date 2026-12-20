import assert from "node:assert/strict";
import {readFileSync,readdirSync} from "node:fs";
import {resolve} from "node:path";
import {wasm,unpack,root,distance} from "./infinity-g3-play.mjs";
import {replay,advance,boards,fork} from "./infinity-g3-replay.mjs";

const w=wasm();
const path=resolve(root,process.argv[2]||"self");
const stats={games:0,frames:0,positions:0,snapshots:0,changed:0,contact:0,shots:0};
for(const f of readdirSync(path).filter(x=>x.endsWith(".dat")).sort().slice(0,8)){
  for(const g of unpack(readFileSync(resolve(path,f)))) {
    let close=false;
    replay(w,g,{before(h,b,t,a){
      const near=distance(b[0])<1;
      if(near&&!close){close=true;stats.contact++;}
      else if(t!==0 && t!==(g.first||750)-5 && !((a[0]&1)&&b[0][27]))return;
      const c=fork(w,h),alt=fork(w,h);
      try {
        assert.deepEqual(boards(w,c),b);
        const altAction=(a[0]+6)%18;
        advance(w,alt,altAction,a[1]);
        advance(w,c,...a);
        const next=boards(w,c);
        if(JSON.stringify(next)!==JSON.stringify(boards(w,alt)))stats.changed++;
        assert.deepEqual(boards(w,h),b);
        stats.positions++;
        for(let j=t+1;j<Math.min(t+17,g.n);j++) {
          const p=advance(w,c,g.actions[j*2],g.actions[j*2+1]);
          if(p&2)stats.shots++;
          stats.snapshots+=2;
          boards(w,c);
        }
      }finally{w.kf_free(c);w.kf_free(alt);}
    }});
    const h=w.kf_new(g.seed,0);
    try{
      let c;
      for(let t=0;t<g.n;t++){
        const b=boards(w,h);
        if(t===Math.max(0,(g.first||750)-21))c=fork(w,h);
        if(c)assert.deepEqual(boards(w,c),b);
        const a=[g.actions[t*2],g.actions[t*2+1]];
        const flags=advance(w,h,...a);
        if(c) {
          assert.equal(advance(w,c,...a),flags);
          assert.deepEqual(boards(w,c),boards(w,h));
        }
      }
      if(c)w.kf_free(c);
    }finally{w.kf_free(h);}
    stats.games++;stats.frames+=g.n;
  }
}
assert.ok(stats.games&&stats.contact&&stats.changed&&stats.shots);
console.log(JSON.stringify(stats));
