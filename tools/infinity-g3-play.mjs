// Collect complete matches on independent, unfiltered starts. The only
// records needed to reconstruct a round are the seed and simultaneous keys.
import {createHash} from "node:crypto";
import {existsSync,mkdirSync,readFileSync,writeFileSync,renameSync} from "node:fs";
import {resolve} from "node:path";
import {parseArgs} from "node:util";
import {Worker,isMainThread,workerData,parentPort} from "node:worker_threads";
import {fileURLToPath} from "node:url";
import {Match,decide} from "../viewer/src/infinity-match.js";
import {Planner,observe,legal,PARAMS,bestOf,warmPlan} from "../viewer/src/infinity.js";
import {loadGuide,policyFor} from "./infinity-arena.mjs";

export const root=resolve("outputs/infinity/g3");
export const bytes=readFileSync("viewer/kf_infinity.wasm");
export const hash=buf=>createHash("sha256").update(buf).digest("hex");
export const wasm=()=>new WebAssembly.Instance(new WebAssembly.Module(bytes)).exports;
export const getJSON=file=>JSON.parse(readFileSync(file));
export function publish(path,data) {
  writeFileSync(path+".tmp",data);
  renameSync(path+".tmp",path);
}
export const distance=b=>Math.hypot(b[28]-b[22],b[29]-b[23])/b[3];
export function random(seed){
  let state=seed>>>0;
  return ()=>((state=Math.imul(1664525,state)+1013904223>>>0)/4294967296);
}
export function makeConfig(seed,mode) {
  const rng=random(seed^0x1903a4d7);
  const enemy=mode==="league"?((seed>>>1)&1):null;
  return [0,1].map(side=>{
    const expert=mode==="strong"||mode==="league";
    const params=expert?PARAMS:[
      .92+.15*rng(),1.07+.2*rng(),[1.3,1.45,1.68,1.9,2.25][Math.floor(rng()*5)],.88+.25*rng()];
    return {enemy:side===enemy?(seed%2?"hybrid_night2":"anchor_v3"):null,
      params,depth:expert?48:(rng()<.24?24:12),width:expert?2:1,
      explore:expert?0:.022,side};
  });
}

// Both seats observe at the same time and cannot inspect the other's keys.
// Reuse at most two steps of a verified plan in uneventful distant positions.
export function choose(b,planner,guide,config,warm,rng,force=false) {
  if(!b[25]||(!b[31]&&!b[7]))return {action:8};
  if(!b[31]){
    planner.load(b,PARAMS,warm);
    return {action:planner.fallback()};
  }
  const d=distance(b);
  if(!force&&d>2.25&&warm.length>1&&(b[4]+config.side)%3!==0&&!b[7]){
    return {action:warm[0]*2,warm:warm.slice(1)};
  }
  const advice=guide.advise(b,config.params);
  planner.load(advice.board,advice.params,warm);
  const rows=legal(b).map(a=>planner.search(a,config.depth,config.width));
  let r=bestOf(rows);
  if(rng&&config.explore&&rng()<config.explore) {
    const good=rows.filter(x=>!x[8]&&x[1]>=r[1]-1.7&&x[1]>-9000);
    if(good.length)r=good[Math.floor(rng()*good.length)];
  }
  return {action:r[0],record:r,rows};
}
export const nextWarm=c=>c.warm??warmPlan(c.record);
export function pack(seed,first,outcome,controls) {
  const n=controls.length/2,buf=Buffer.alloc(9+2*n);
  buf.writeUInt32LE(seed,0);buf.writeUInt16LE(n,4);buf.writeUInt16LE(first,6);buf[8]=outcome;
  buf.set(controls,9);
  return buf;
}
export function* unpack(buf) {
  for(let k=0;k<buf.length;) {
    const seed=buf.readUInt32LE(k),n=buf.readUInt16LE(k+4),first=buf.readUInt16LE(k+6),outcome=buf[k+8];
    const actions=buf.subarray(k+9,k+9+n*2);
    if(!n||n>910||first>750||outcome>3||n*2!==actions.length||!actions.every(x=>x<18))throw Error("Bad game "+seed);
    yield {seed,n,first,outcome,actions};
    k+=9+n*2;
  }
}
function play(seed,mode,w,planners,guide,enemies) {
  const match=new Match(w,{seed,opponent:"self"},null);
  const config=makeConfig(seed,mode);
  const rng=random(seed);
  const controls=[];
  let warm=[[],[]];
  try {
    while(!match.winner) {
      const views=[match.board(),observe(w,match.handle,1)];
      const choices=views.map((b,i)=>config[i].enemy?
        {action:decide(w,match.handle,i,enemies[config[i].enemy])}:
        choose(b,planners[i],guide,config[i],warm[i],rng));
      controls.push(choices[0].action,choices[1].action);
      warm=choices.map(nextWarm);
      match.step({...choices[0],ms:0},choices[1].action);
    }
    return pack(seed,match.firstFrame,["win","loss","double","timeout"].indexOf(match.winner),controls);
  }finally{match.close();}
}
export async function farm(url,spec,jobs,n,progress) {
  if(!jobs.length)return;
  let cur=0;
  const pool=[];
  try {
    await Promise.all(Array.from({length:Math.min(n,jobs.length)},()=>new Promise((done,fail)=>{
      const worker=new Worker(url,{workerData:spec});
      pool.push(worker);
      const dispatch=()=>worker.postMessage(jobs[cur++]??null);
      worker.on("error",fail);
      worker.on("exit",code=>code?fail(Error("worker exit "+code)):done());
      worker.on("message",res=>{try{progress(res);dispatch();}catch(e){fail(e);}});
      dispatch();
    })));
  }catch(e){await Promise.all(pool.map(w=>w.terminate()));throw e;}
}
export function batches(folder,spec,chunk) {
  mkdirSync(folder,{recursive:true});
  const manifest=resolve(folder,"manifest.json");
  const config=JSON.stringify({...spec,chunk});
  if(existsSync(manifest)&&readFileSync(manifest,"utf8")!==config)throw Error("Existing batch differs");
  publish(manifest,config);
  const jobs=[];
  for(let i=0;i<spec.games;i+=chunk) {
    const path=resolve(folder,i+".dat");
    if(!existsSync(path))jobs.push({path,offset:i,n:Math.min(chunk,spec.games-i)});
  }
  return jobs;
}

if(workerData?.task==="g3play") {
  const w=wasm(),planners=[new Planner(w),new Planner(w)],guide=loadGuide();
  const enemies=workerData.mode==="league"?Object.fromEntries(["anchor_v3","hybrid_night2"].map(k=>[k,policyFor(k)])):{};
  parentPort.on("message",job=>{
    if(!job){planners.forEach(p=>p.close());parentPort.close();return;}
    const games=Array.from({length:job.n},(_,i)=>play(workerData.seed+job.offset+i,workerData.mode,w,planners,guide,enemies));
    const buf=Buffer.concat(games);
    publish(job.path,buf);
    parentPort.postMessage({games:job.n,frames:(buf.length-9*job.n)/2});
  });
}
if(isMainThread && process.argv[1] && resolve(process.argv[1])===fileURLToPath(import.meta.url)) {
  const {values:a}=parseArgs({options:{
    seed:{type:"string",default:"11000000"},games:{type:"string",default:"8192"},
    mode:{type:"string",default:"self"},threads:{type:"string",default:"18"}
  }});
  for(const k of ["seed","games","threads"])if(!Number.isInteger(a[k]=+a[k])||a[k]<=0)throw Error("Bad "+k);
  if(a.threads>32||a.seed+a.games>2**24||!["league","self","strong"].includes(a.mode))throw Error("Invalid job");
  const {seed,mode,games}=a,dir=resolve(root,mode);
  const spec={task:"g3play",mode,seed,games,engine:hash(bytes),g1:getJSON("viewer/assets/infinity_guide_v1.json").sha256};
  if(mode==="league")for(const k of ["anchor_v3","hybrid_night2"])spec[k]=hash(readFileSync("viewer/assets/"+k+".bin"));
  const jobs=batches(dir,spec,8);
  let n=games-jobs.reduce((s,j)=>s+j.n,0),frames=0;
  const start=performance.now();
  console.log("starting",mode,n,games,new Date().toISOString());
  await farm(new URL(import.meta.url),spec,jobs,a.threads,r=>{
    n+=r.games;frames+=r.frames;
    if(n<=64||n%64===0||n===games)console.log(n,"/",games,frames,"frames",(frames/(performance.now()-start)*1000).toFixed(1),"f/s");
  });
  const stats={games:0,frames:0,decisions:0,results:[0,0,0,0]};
  for(let i=0;i<games;i+=8)for(const g of unpack(readFileSync(resolve(dir,i+".dat")))){
    if(g.seed!==seed+stats.games++)throw Error("Seed sequence mismatch");
    stats.frames+=g.n;stats.decisions+=g.first||750;stats.results[g.outcome]++;
  }
  if(stats.games!==games)throw Error("Incomplete games");
  publish(resolve(dir,"totals.json"),JSON.stringify(stats));
  console.log(JSON.stringify(stats));
}
