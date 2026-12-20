import {readFileSync} from "node:fs";
import {createHash} from "node:crypto";
import {InfinityG2,G2_ID} from "../viewer/src/infinity-g2.js";
import {legal,bestOf} from "../viewer/src/infinity.js";

const hash=b=>createHash("sha256").update(b).digest("hex");

export function loadG2(intermediate=false) {
  const base=intermediate?"../outputs/infinity/g2/":"../viewer/assets/";
  const name=intermediate?"intermediate":G2_ID;
  const file=f=>readFileSync(new URL(base+f,import.meta.url));
  const meta=JSON.parse(file(name+".json"));
  const nn=file(name+".bin"), sim=file(intermediate?"tree.wasm":"infinity_g2_tree.wasm");
  if(hash(nn)!==meta.sha256 || hash(sim)!==meta.physics)throw Error("G2 artifacts do not match");
  return new InfinityG2(meta,new Float32Array(nn.buffer,nn.byteOffset,nn.length/4),new WebAssembly.Module(sim));
}

export function trainingTree(){
  const model=loadG2(true);
  return (b,planner,rng,params,warm,i,frame)=>{
    if(!b[25]||(!b[31]&&!b[7]))return {action:8};
    if(!b[31]){
      planner.load(b,params,warm);
      return {action:planner.fallback()};
    }
    const d=Math.hypot(b[22]-b[28],b[23]-b[29])/b[3];
    const {root}=model.search(b,d<1.2?24:d<2.25?16:6,Infinity,rng);
    const pi=Array(18).fill(0);
    let action=8,top=-Infinity;
    for(const e of root.own){
      pi[e.a]=e.n;
      if(e.n>top){top=e.n;action=e.a;}
    }
    // The generated policy label is always the unmodified visit histogram.
    // Interleave sharper physical continuations with exploratory play.
    if((frame+i)%3===0) {
      planner.load(b,params,warm);
      const rows=legal(b).map(a=>planner.search(a,12,1));
      const best=bestOf(rows);
      let record=best,score=-Infinity;
      for(const r of rows) {
        if(r[8]||r[1]<best[1]-2||r[1]<-9000)continue;
        const value=r[1]+2.2*Math.sqrt(pi[r[0]]/root.n);
        if(value>score){score=value;record=r;}
      }
      return {action:record[0],target:best[0],record,pi};
    }
    const target=action;
    if(rng()<.42) {
      let n=rng()*root.n;
      for(const e of root.own)if((n-=e.n)<0){action=e.a;break;}
    }
    return {action,target,pi};
  };
}
