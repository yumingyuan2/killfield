// node tools/infinity-guide-data.mjs [run directory] [--fresh-only]
// No critic labels are read from the recorded search. Replay and adjudicate.
import {readFileSync,readdirSync,openSync,closeSync,writeSync,writeFileSync} from "node:fs";
import {resolve} from "node:path";
import {createHash} from "node:crypto";
import {observe} from "../viewer/src/infinity.js";
import {render,MATCH_FRAMES} from "../viewer/src/infinity-match.js";
import {features,INPUTS} from "../viewer/src/infinity-guide.js";

const run=resolve(process.argv.slice(2).find(x=>!x.startsWith("--"))??"outputs/infinity/guide1");
const bytes=readFileSync(new URL("../viewer/kf_infinity.wasm",import.meta.url));
const hash=data=>createHash("sha256").update(data).digest("hex");
const engine=hash(bytes);
const {instance:{exports:w}}=await WebAssembly.instantiate(bytes);
const stride=INPUTS+7;
const index={engine,stride,inputs:INPUTS,games:0,duplicates:0,rows:0,byOpponent:{},outcomes:[0,0,0,0],files:[]};
const seen=new Set(),seeds=new Set();
const fd=openSync(resolve(run,"samples.f32"),"w");
function replay(g,source) {
  const {seed,seat,actions,opponent}=g;
  if(!Number.isInteger(seed)||seed<0||seed>2**24||![0,1].includes(seat)||
     !actions.every(row=>row.length===2 && row.every(a=>Number.isInteger(a)&&a>=0&&a<18))) throw Error(source);
  const key=hash(JSON.stringify([seed,seat,actions]));
  if(seen.has(key)) {index.duplicates++;return;}
  seen.add(key);
  const seats=opponent==="self"?[seat,1-seat]:[seat];
  const data=new Float32Array(actions.length*seats.length*stride);
  const death=[Infinity,Infinity];
  let outcome,used=0;
  const h=w.kf_new(seed,0);
  try{
    for(let t=0;t<actions.length;t++) {
      if(outcome!==undefined) throw Error("Trailing frames "+source);
      const row=actions[t];
      if(!Number.isFinite(Math.min(...death))) for(const side of seats) {
        const b=observe(w,h,side);
        if(!b[25]||!b[31]) throw Error("Settlement frame");
        data.set([seed,t,side,row[side],row[1-side]],used);
        data.set(features(b),used+7);
        used+=stride;
      }
      w.kf_set_hybrid_action(h,0,row[0]);
      w.kf_set_hybrid_action(h,1,row[1]);
      const flags=w.kf_step(h);
      const buf=render(w,h);
      for(let i=0;i<2;i++) if(!buf[138+4*buf[5]+6*i+3]) death[i]=Math.min(death[i],t+1);
      if(flags&64) outcome=buf[15]===0||buf[15]===1?buf[15]:2;
      if(t+1>=MATCH_FRAMES && buf[12]===2) outcome=3;
    }
  }finally{w.kf_free(h);}
  const relative=side=>outcome<2?Number(side!==outcome):outcome;
  if(["win","loss","double","timeout"][relative(seat)]!==g.result.outcome ||
    (Math.min(...death)<Infinity?Math.min(...death):0)!==g.result.firstFrame) {
    throw Error("Replay mismatch "+source+" "+[seed,seat,g.result.outcome,outcome,...death,g.result.firstFrame]);
  }
  for(let i=0;i<used;i+=stride) {
    const side=data[i+2],end=data[i+1]+24;
    data[i+2]=relative(side);
    data[i+5]=Number(death[side]<=end);
    data[i+6]=Number(death[1-side]<=end);
  }
  writeSync(fd,data.subarray(0,used));
  seeds.add(seed);
  index.files.push([source,seat,key]);
  index.outcomes[relative(seat)]++;
  index.games++;
  index.rows+=used/stride;
  index.byOpponent[opponent]=(index.byOpponent[opponent]??0)+1;
}
try {
  for(const name of readdirSync(resolve(run,"games")).sort()) {
    if(!/^\d+\.json$/.test(name))continue;
    const games=JSON.parse(readFileSync(resolve(run,"games",name)));
    if(games.length!==2||games.some(g=>g.engine!==engine))throw Error("Invalid pair "+name);
    for(const g of games)replay(g,"games/"+name);
  }
  if(!process.argv.includes("--fresh-only")) {
    const root="outputs/infinity";
    for(const dir of readdirSync(root).filter(d=>/^v(?:[5-9]|1\d|20)(?:\D|$)/.test(d)).sort()) {
      for(const file of readdirSync(resolve(root,dir)).sort()) {
        if(!/^\d+-[01]\.json$/.test(file))continue;
        replay(JSON.parse(readFileSync(resolve(root,dir,file))),dir+"/"+file);
      }
    }
  }
}finally{closeSync(fd);}
index.seeds=seeds.size;
writeFileSync(resolve(run,"samples.json"),JSON.stringify(index));
console.log({...index,files:index.files.length});
