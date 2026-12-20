// Self-play only. Pick genuine starts by initial public geometry, never by
// outcome. Both seats commit their controls before applying either action.
import { mkdirSync,readFileSync,writeFileSync,renameSync,existsSync } from "node:fs";
import { resolve } from "node:path";
import { createHash } from "node:crypto";
import { parseArgs } from "node:util";
import { Worker,isMainThread,workerData,parentPort } from "node:worker_threads";
import { Planner,PARAMS,observe,legal,warmPlan,bestOf } from "../viewer/src/infinity.js";
import { features } from "../viewer/src/infinity-guide.js";
import { Match } from "../viewer/src/infinity-match.js";
import { loadGuide } from "./infinity-arena.mjs";

const bytes=readFileSync(new URL("../viewer/kf_infinity.wasm",import.meta.url));
const engine=createHash("sha256").update(bytes).digest("hex");
const {instance:{exports:w}}=await WebAssembly.instantiate(bytes);
function random(seed){
  let s=seed>>>0;
  return ()=>((s=(Math.imul(s,1664525)+1013904223)>>>0)/4294967296);
}
const distance=b=>Math.hypot(b[22]-b[28],b[23]-b[29])/b[3];
function starts(first,n) {
  const seeds=[];
  for(let seed=first;seeds.length<n;seed++){
    if(seed>=2**24) throw Error("Exhausted seed interval");
    if(seeds.length%6===5){seeds.push(seed);continue;}
    const h=w.kf_new(seed,0);
    const b=observe(w,h,0);
    if(distance(b)<=2.25 && features(b)[62])seeds.push(seed);
    w.kf_free(h);
  }
  return seeds;
}
function choose(b,planner,guide,rng,params,warm,side,frame) {
  if(!b[25]||(!b[31]&&!b[7]))return {action:8};
  const d=distance(b);
  if(!b[31]) {
    planner.load(b,params,warm);
    return {action:planner.fallback()};
  }
  // Mix policy rollouts with fresh beam expansions. Teacher labels are
  // stored separately so an exploratory sample is never its own target.
  const expand=(frame+side)%(d<1.65?2:5)===0;
  const actions=legal(b);
  if(!expand) {
    const z=guide.forward(features(b));
    const temperature=.45+.35*rng();
    let score=-Infinity,action=8;
    for(const a of actions) {
      const s=z[a]-temperature*Math.log(-Math.log(Math.max(1e-9,rng())))+
        ((a&1)&&d<1.8?1.6:0);
      if(s>score){score=s;action=a;}
    }
    return {action};
  }
  const advice=guide.advise(b,params);
  planner.load(advice.board,advice.params,warm);
  const records=actions.map(a=>planner.search(a,12,1));
  const best=bestOf(records);
  let record=best;
  if(rng()<.16) {
    const viable=records.filter(r=>!r[8]&&r[1]>=best[1]-2.5&&r[1]>-9000);
    if(viable.length)record=viable[Math.floor(rng()*viable.length)];
  }
  return {action:record[0],target:best[0],record};
}
function play(seed,planners,guide,tree) {
  const game=new Match(w,{seed,opponent:"self"},null);
  const rng=random(seed);
  const params=[0,1].map(()=>PARAMS.map(x=>x*(.86+.28*rng())));
  const rows=[],warm=[[],[]];
  try{
    while(!game.winner) {
      const views=[game.board(), observe(w,game.handle,1)];
      const choices=views.map((b,i)=>tree?tree(b,planners[i],rng,params[i],warm[i],i,game.frames):
        choose(b,planners[i],guide,rng,params[i],warm[i],i,game.frames));
      const [a,b]=choices;
      rows.push([a.action,b.action,a.target??-1,b.target??-1,...(tree?[a.pi,b.pi]:[])]);
      for(let i=0;i<2;i++)warm[i]=warmPlan(choices[i].record);
      game.step({...a,ms:0,nodes:0},b.action);
    }
    return {seed,outcome:game.winner,first:game.firstFrame,rows};
  }finally{game.close();}
}

if(!isMainThread) {
  const guide=loadGuide(),planners=[new Planner(w),new Planner(w)];
  const tree=workerData.tree?(await import("./infinity-g2-train-tree.mjs")).trainingTree():null;
  parentPort.on("message",job=>{
    if(!job) {planners.forEach(p=>p.close());parentPort.close();return;}
    const {file,seed}=job;
    const game=play(seed,planners,guide,tree);
    writeFileSync(file+".tmp",JSON.stringify(game));
    renameSync(file+".tmp",file);
    parentPort.postMessage(game.rows.length);
  });
}else{
  const {values:a}=parseArgs({options:{
    games:{type:"string",default:"4096"},threads:{type:"string",default:"16"},
    seed:{type:"string",default:"8000000"},dir:{type:"string",default:"outputs/infinity/g2/bootstrap"},
    tree:{type:"boolean",default:false}
  }});
  for(const k of ["games","threads","seed"]) {
    a[k]=+a[k];if(!Number.isInteger(a[k])||a[k]<1)throw Error(k);
  }
  if(a.threads>32||a.games>50000)throw Error("Invalid batch");
  mkdirSync(a.dir,{recursive:true});
  const manifest=resolve(a.dir,"manifest.json");
  const spec={engine,tree:a.tree,seeds:starts(a.seed,a.games)};
  if(a.tree)spec.teacher=JSON.parse(readFileSync("outputs/infinity/g2/intermediate.json")).sha256;
  if(existsSync(manifest)&&readFileSync(manifest,"utf8")!==JSON.stringify(spec))throw Error("Resume mismatch");
  writeFileSync(manifest,JSON.stringify(spec));
  const jobs=spec.seeds.map(seed=>({file:resolve(a.dir,seed+".json"),seed})).filter(j=>!existsSync(j.file));
  let n=a.games-jobs.length,total=0;
  console.log("Scheduled",jobs.length,"starts, last seed",spec.seeds.at(-1));
  await Promise.all(Array.from({length:Math.min(a.threads,jobs.length)},()=>new Promise((done,fail)=>{
    const worker=new Worker(new URL(import.meta.url),{workerData:a});
    const dispatch=()=>worker.postMessage(jobs.pop()??null);
    worker.on("message",f=>{
      total+=f;
      if(++n%64===0||n===a.games)console.log(n,"/",a.games,total,"new frames");
      dispatch();
    });
    worker.on("error",fail);worker.on("exit",c=>c?fail(Error("worker "+c)):done());
    dispatch();
  })));
}
