// Compact, deterministic search-teacher games. Both players choose before
// either input is applied. One JSON per complete paired start, resumable.
import { readFileSync, existsSync, mkdirSync, renameSync } from "node:fs";
import { resolve } from "node:path";
import { parseArgs } from "node:util";
import { Worker,isMainThread,parentPort,workerData } from "node:worker_threads";
import { Planner, PARAMS, observe, warmPlan } from "../viewer/src/infinity.js";
import { Match } from "../viewer/src/infinity-match.js";
import { fixedChoice,loadGuide,policyFor,saveJSON } from "./infinity-arena.mjs";
import { GUIDE_ID } from "../viewer/src/infinity-guide.js";
import { createHash } from "node:crypto";

const bytes=readFileSync(new URL("../viewer/kf_infinity.wasm",import.meta.url));
const digest=createHash("sha256").update(bytes).digest("hex");
const opponents=["hybrid_night2","anchor_v3","self","hybrid_night2","anchor_v3","self","hybrid_night2","hybrid"];
async function collect({jobs,dir,seed:start,guide}) {
  const {instance:{exports:w}}=await WebAssembly.instantiate(bytes);
  const model=guide?loadGuide():null;
  const teacher=guide?JSON.parse(readFileSync(new URL("../viewer/assets/"+GUIDE_ID+".json",import.meta.url))).sha256:null;
  const policies=new Map([...new Set(opponents)].filter(k=>k!=="self").map(k=>[k,policyFor(k)]));
  const main=new Planner(w),other=new Planner(w);
  for(const seed of jobs) {
    const file=resolve(dir,seed+".json");
    const index=seed-start;
    const opponent=opponents[index%opponents.length];
    const options={params:PARAMS,depth:[24,48,24,96][(index>>3)%4],width:(index>>3)%4===3?3:2};
    const guided={...options,model};
    if(existsSync(file)){
      const saved=JSON.parse(readFileSync(file));
      if(saved.length!==2||saved.some((g,s)=>g.engine!==digest||g.seed!==seed||g.seat!==s||
        g.opponent!==opponent||g.depth!==options.depth||g.width!==options.width||
        (g.teacher??null)!==teacher||String(g.params)!==String(PARAMS))) throw Error("Resume mismatch");
      parentPort.postMessage(0);
      continue;
    }
    const games=[];
    for(const seat of [0,1]){
      const game=new Match(w,{seed,seat,opponent},policies.get(opponent));
      const actions=[];
      let warm=[];
      try{
        while(!game.winner){
          const board=game.board();
          const chosen=fixedChoice(main,board,game.warm,guided);
          let reply;
          if(opponent==="self"){
            // Keep an independent pure search opponent when G1 is teaching.
            const c=fixedChoice(other,observe(w,game.handle,1-seat),warm,options);
            reply=c.action;warm=warmPlan(c.record);
          }else reply=game.opponentAction();
          actions.push(seat?[reply,chosen.action]:[chosen.action,reply]);
          game.step(chosen,reply);
        }
        games.push({engine:digest,teacher,seed,seat,opponent,actions,result:game.result(),...options});
      }finally{game.close();}
    }
    saveJSON(file+".part",games);renameSync(file+".part",file);
    parentPort.postMessage(games.reduce((n,g)=>n+g.actions.length,0));
  }
  main.close();other.close();
}
if(!isMainThread) await collect(workerData);
else{
  const {values:o}=parseArgs({options:{
    guide:{type:"boolean"},
    seed:{type:"string",default:"2700000"},maps:{type:"string",default:"384"},
    threads:{type:"string",default:"12"},dir:{type:"string",default:"outputs/infinity/guide1/games"},
  }});
  for(const [key,max] of [["seed",4294900000],["maps",50000],["threads",32]]){
    o[key]=Number(o[key]);if(!Number.isInteger(o[key])||o[key]<1||o[key]>max)throw Error(key);
  }
  if(o.seed+o.maps-1>2**24) throw Error("Seed must fit the exact float32 sample header");
  mkdirSync(o.dir,{recursive:true});
  let count=0,frames=0;
  const n=Math.min(o.maps,o.threads);
  const buckets=Array.from({length:n},()=>[]);
  for(let i=0;i<o.maps;i++)buckets[(i+Math.floor(i/n))%n].push(o.seed+i);
  await Promise.all(buckets.map(jobs=>new Promise((done,fail)=>{
    const w=new Worker(new URL(import.meta.url),{workerData:{...o,jobs}});
    w.on("message",f=>{frames+=f;if(++count%16===0) console.log(count,"/",o.maps,"pairs",frames,"new frames");});
    w.on("error",fail);w.on("exit",c=>c?fail(Error("worker "+c)):done());
  })));
  console.log(count,"pairs completed");
}
