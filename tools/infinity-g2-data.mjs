// Reconstruct inputs from the pre-commit snapshot, use actual first hits,
// later double kills, and observed shots for labels only.
import {readFileSync,writeFileSync,mkdirSync,openSync,writeSync,closeSync} from "node:fs";
import {createHash} from "node:crypto";
import {tmpdir} from "node:os";
import {resolve} from "node:path";
import {Worker,isMainThread,parentPort,workerData} from "node:worker_threads";
import {observe} from "../viewer/src/infinity.js";
import {render,MATCH_FRAMES} from "../viewer/src/infinity-match.js";
import {Rollout,G2_INPUTS} from "../viewer/src/infinity-g2-physics.js";

const root=resolve("outputs/infinity/g2");
const scratch=resolve(tmpdir(),"killfield-g2-samples");
const stride=32+G2_INPUTS;
const bytes=readFileSync("viewer/kf_infinity.wasm");
const digest=createHash("sha256").update(bytes).digest("hex");
const tree=readFileSync(resolve(root,"tree.wasm"));

function encode(w,sim,game,stats,fd) {
  const {seed,rows}=game;
  const h=w.kf_new(seed,0);
  const hit=[Infinity,Infinity], fired=[[],[]];
  const n=game.first||MATCH_FRAMES;
  const data=new Float32Array(n*stride*2);
  let outcome;
  try {
    for(let t=0;t<rows.length;t++){
      if(outcome!=null)throw Error("Trailing controls");
      const row=rows[t];
      if(t<n)for(let j=0;j<2;j++) {
        const b=observe(w,h,j);
        if(!b[25]||!b[31])throw Error("Settlement in data");
        const k=(t*2+j)*stride;
        const d=Math.hypot(b[22]-b[28],b[23]-b[29])/b[3];
        const pi=row[4+j];
        data.set([seed,t,0,row[j],row[1-j],row[2+j],d],k);
        if(pi){
          const visits=pi.reduce((a,b)=>a+b,0);
          if(pi.length!==18||!visits||!pi.every(v=>Number.isInteger(v)&&v>=0))throw Error("Invalid root policy");
          data[k+13]=1;
          data.set(pi.map(n=>n/visits),k+14);
          stats.policies++;
        }
        data.set(sim.input(b),k+32);
        stats.close+=Number(d<1);
        stats.contact+=Number(d<1.65);
        stats.labels+=Number(row[j+2]>=0);
      }
      for(let j=0;j<2;j++)w.kf_set_hybrid_action(h,j,row[j]);
      const flags=w.kf_step(h),buf=render(w,h);
      for(let j=0;j<2;j++){
        if(!buf[138+4*buf[5]+6*j+3])hit[j]=Math.min(hit[j],t+1);
        if((flags&2)&&w.kf_infinity_shots(h,j)>fired[j].length)fired[j].push(t);
      }
      if(flags&64)outcome=buf[15]===0||buf[15]===1?buf[15]:2;
      if(t+1===MATCH_FRAMES&&buf[12]===2)outcome=3;
    }
  }finally{w.kf_free(h);}
  if((Math.min(...hit,750)!==n)||["win","loss","double","timeout"][outcome]!==game.outcome)
    throw Error("Replay adjudication mismatch "+seed);
  for(let t=0;t<n;t++)for(let j=0;j<2;j++) {
    const k=(t*2+j)*stride;
    data[k+2]=outcome<2?outcome^j:outcome;
    for(let p=0;p<2;p++){
      const s=p^j;
      data[k+7+p]=Number(hit[s]<=t+8);
      data[k+9+p]=Number(hit[s]<=t+24);
      data[k+11+p]=Number(fired[s].some(f=>f>=t&&f<t+3&&f<n));
    }
  }
  stats.rows+=2*n;
  stats.games++;
  stats.fires+=fired[0].length+fired[1].length;
  stats.outcomes[outcome]++;
  const part=Buffer.from(data.buffer);
  for(let k=0;k<part.length;)k+=writeSync(fd,part,k);
}
function counters(){
  return {rows:0,games:0,close:0,contact:0,policies:0,labels:0,fires:0,outcomes:[0,0,0,0]};
}
if(!isMainThread){
  const {instance:{exports:w}}=await WebAssembly.instantiate(bytes);
  const sim=new Rollout(new WebAssembly.Module(tree));
  const {seeds,dir,file}=workerData;
  const fd=openSync(file,"w"),stats=counters();
  try{
    for(const seed of seeds){
      const game=JSON.parse(readFileSync(resolve(dir,seed+".json")));
      if(game.seed!==seed)throw Error("Seed mismatch");
      encode(w,sim,game,stats,fd);
    }
  }finally{sim.close();closeSync(fd);}
  parentPort.postMessage(stats);
}else{
  const stage=process.argv[2]||"bootstrap";
  if(!/^[a-z0-9-]+$/.test(stage))throw Error("Bad stage");
  const dir=resolve(root,stage);
  const {seeds,engine}=JSON.parse(readFileSync(resolve(dir,"manifest.json")));
  if(digest!==engine||new Set(seeds).size!==seeds.length)throw Error("Unmatched data");
  mkdirSync(scratch,{recursive:true});
  const stats=counters(),parts=[];
  const count=Math.min(10,seeds.length);
  await Promise.all(Array.from({length:count},(_,i)=>new Promise((done,fail)=>{
    const file=resolve(scratch,stage+"-"+i+".f32");
    parts.push(file);
    const worker=new Worker(new URL(import.meta.url),{workerData:{dir,file,seeds:seeds.filter((_,j)=>j%count===i)}});
    worker.on("message",s=>{
      for(const key of Object.keys(stats)){
        if(key==="outcomes")s.outcomes.forEach((v,j)=>stats.outcomes[j]+=v);
        else stats[key]+=s[key];
      }
    });
    worker.on("error",fail);
    worker.on("exit",code=>code?fail(Error("encoder exit "+code)):done());
  })));
  if(stats.games!==seeds.length)throw Error("Incomplete run");
  writeFileSync(resolve(root,stage+".json"),JSON.stringify({stride,parts,stats,engine,tree:createHash("sha256").update(tree).digest("hex")}));
  console.log(stage,JSON.stringify(stats));
}
