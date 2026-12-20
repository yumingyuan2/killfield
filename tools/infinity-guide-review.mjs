// Paired comparisons use one statistical unit per map. A separate replay
// pass lists concrete positions where the 24-frame death estimate was low.
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { GUIDE_ID } from "../viewer/src/infinity-guide.js";
import { G2_ID } from "../viewer/src/infinity-g2.js";
import { observe, Planner, warmPlan, legal } from "../viewer/src/infinity.js";
import { fixedChoice, loadGuide, policyFor, saveJSON } from "./infinity-arena.mjs";
import { loadG2 } from "./infinity-g2-train-tree.mjs";
import { Match, render } from "../viewer/src/infinity-match.js";
import { openExhibition, playExhibition } from "../viewer/src/infinity-view.js";

const read=path=>JSON.parse(readFileSync(path,"utf8"));
const average=xs=>xs.reduce((s,x)=>s+x,0)/xs.length;

function paired(pairs) {
  const seats=new Set(), diffs=new Map(), flips={};
  const counts=()=>({win:0,loss:0,double:0,timeout:0,emptyFrames:0,decisions:0});
  const baseline=counts(),guided=counts();
  const first=pairs[0][0],second=pairs[0][1];
  const opponent=(first.options??first.spec).opponent;
  for(const [base,model] of pairs) {
    const x=base.options??base.spec, y=model.options??model.spec;
    if(base.version!==first.version||model.version!==second.version||base.version===model.version||
       ![GUIDE_ID,G2_ID].includes(model.version)||base.complete===false||model.complete===false||
       x.opponent!==opponent||base.results.length!==model.results.length)
      throw Error("Expected matched, completed comparisons of two versions");
    for(const k of ["opponent","depth","width","adaptive","params","mode","hz","frameMs","frameLimit","delay"]) {
      if(JSON.stringify(x[k])!==JSON.stringify(y[k]))throw Error("Different "+k);
    }
    for(let i=0;i<base.results.length;i++) {
      const a=base.results[i], b=model.results[i];
      const key=a.seed+"-"+a.seat;
      if(a.seed!==b.seed||a.seat!==b.seat||seats.has(key)||![0,1].includes(a.seat))
        throw Error("Missing or duplicate counterpart for "+key);
      seats.add(key);
      for(const [side,r] of [[baseline,a],[guided,b]]) {
        side[r.outcome]++;side.emptyFrames+=r.emptyFrames;side.decisions+=r.decisions;
      }
      const f=a.outcome+"->"+b.outcome;
      flips[f]=(flips[f]??0)+1;
      diffs.set(a.seed,(diffs.get(a.seed)??0)+(Number(b.outcome==="win")-Number(a.outcome==="win"))/2);
    }
  }
  const n=diffs.size, values=[...diffs.values()];
  if(n<2||n*2!==seats.size)throw Error("Need both seats on at least two maps");
  const delta=average(values);
  const margin=1.96*Math.sqrt(average(values.map(x=>(x-delta)**2))/(n-1));
  return {opponent,versions:[first.version,second.version],maps:n,games:2*n,baseline,guided,flips,delta,approx95:[delta-margin,delta+margin]};
}

function review(dir) {
  const summary=read(resolve(dir,"summary.json"));
  if(![GUIDE_ID,G2_ID].includes(summary.version)||summary.complete===false)throw Error("Expected a completed guide batch");
  const w=new WebAssembly.Instance(new WebAssembly.Module(readFileSync(
    new URL("../viewer/kf_infinity.wasm",import.meta.url)))).exports;
  const losses=[];
  const contact={games:0,win:0,loss:0,double:0,timeout:0,frames:0,still:0,empty:0,earlyShot:0};
  const search={decisions:0,visits:0,expanded:0,depthSum:0,maxDepth:0};
  let nearRisk=0;
  let frames=0, brier=0, rate=0;
  for(const result of summary.results) {
    const record=read(resolve(dir,result.seed+"-"+result.seat+".json"));
    if(record.version!==summary.version||record.seat!==result.seat||record.seed!==result.seed)
      throw Error("Replay identity mismatch");
    const h=openExhibition(w,record);
    try {
      const {seat,diagnostics,actions}=record;
      let firstContact=false,lastShot=-Infinity;
      const near=[];
      let death=Infinity;
      for(let i=0;i<actions.length;i++) {
        const before=observe(w,h,seat);
        if(before[25]&&before[31]&&Math.hypot(before[22]-before[28],before[23]-before[29])<before[3]) {
          near[i]=true;
          if(!firstContact) {
            contact.games++;
            contact[result.outcome]++;
            if(i-lastShot<=12)contact.earlyShot++;
            firstContact=true;
          }
          contact.frames++;
          if(before[8]>=3)contact.still++;
          if(!before[26])contact.empty++;
        }
        const shots=w.kf_infinity_shots(h,seat);
        const flags=playExhibition(w,h,actions[i]);
        if(w.kf_infinity_shots(h,seat)>shots)lastShot=i;
        if(flags&16) {
          const buf=render(w,h);
          if(!buf[138+buf[5]*4+6*seat+3]&&!Number.isFinite(death)) {
            death=i+1;
            if(result.outcome==="loss") {
              const past=diagnostics[Math.max(0,death-6)].guide;
              losses.push({seed:result.seed,seat,death,
                distance:Math.hypot(before[22]-before[28],before[23]-before[29])/before[3],
                ammo:before[26],enemyAmmo:before[32],bullets:before[7],
                forecastFrame:Math.max(1,death-5),risk:past?.risk,v:past?.v});
            }
          }
        }
      }
      for(let i=0;i<diagnostics.length;i++) {
        const guide=diagnostics[i].guide;
        if(!guide)continue;
        const y=Number(death>i&&death<=i+24);
        brier+=(guide.risk-y)**2;rate+=y;frames++;
        if(near[i])nearRisk+=(guide.risk-y)**2;
        if(Number.isFinite(guide.visits)){
          search.decisions++;search.visits+=guide.visits;search.expanded+=guide.expanded;
          search.depthSum+=guide.ply;search.maxDepth=Math.max(search.maxDepth,guide.ply);
        }
      }
    } finally {w.kf_free(h);}
  }
  if(!frames||losses.length!==summary.summary.loss)throw Error("Replay and batch disagree");
  losses.sort((a,b)=>a.risk-b.risk);
  return {frames,contact,search,nearRiskBrier:contact.frames?nearRisk/contact.frames:null,
    deathWithin24:rate/frames,riskBrier:brier/frames,lossCount:losses.length,
    closerThanOneCell:losses.filter(x=>x.distance<1).length,
    empty:losses.filter(x=>x.ammo===0).length,
    lowRiskBeforeLoss:losses.filter(x=>x.risk<.2).length,losses};
}

function loadRecordedGuide(g) {
  if(g.mode==="dev" && g.version===G2_ID)return loadG2();
  if(g.mode==="dev" && g.version===GUIDE_ID)return loadGuide();
  throw Error("Expected a fixed-work G1 or G2 replay");
}

// Reproduce every guided choice, including its warm continuation, before
// examining the motion alternatives. The counterfactual shares the actual
// public history. It cannot tell us the result of a different whole game.
function explain(file) {
  const g=read(file);
  if(!g.result.firstFrame)throw Error("Expected a replay with a hit");
  const model=loadRecordedGuide(g);
  const w=new WebAssembly.Instance(new WebAssembly.Module(readFileSync(
    new URL("../viewer/kf_infinity.wasm",import.meta.url)))).exports;
  const h=openExhibition(w,g);
  const assisted=new Planner(w), plain=new Planner(w);
  const options={depth:g.depth,width:g.width,params:g.params};
  const guided={...options,model};
  let warm=[];
  const frames=[];
  try {
    for(let i=0;i<g.result.firstFrame;i++) {
      const b=observe(w,h,g.seat,g.adaptive);
      const actual=fixedChoice(assisted,b,warm,guided);
      if(actual.action!==g.actions[i][g.seat]||Math.abs(actual.record[1]-g.diagnostics[i].value)>1e-5)
        throw Error("Different search at frame "+(i+1));
      if(i>=g.result.firstFrame-24) {
        const alternative=fixedChoice(plain,b,warm,options);
        const viable=legal(b).filter(a=>{
          const r=assisted.search(a,g.depth,g.width);
          return !r[8] && r[1]>-9000;
        });
        frames.push({frame:i+1,chosen:actual.action,plain:alternative.action,viable,
          distance:Math.hypot(b[22]-b[28],b[23]-b[29])/b[3],ammo:b[26],canFire:!!b[27],
          visits:actual.guide.visits,treeValue:actual.guide.treeValue,risk8:actual.guide.risk8,fire3:actual.guide.fire3,
          impactIn:actual.record[8]||null,score:actual.record[1],v:actual.guide.v,risk:actual.guide.risk});
      }
      warm=warmPlan(actual.record);
      playExhibition(w,h,g.actions[i]);
    }
  } finally { assisted.close();plain.close();w.kf_free(h); }
  return {seed:g.seed,seat:g.seat,firstFrame:g.result.firstFrame,frames};
}

// Replace only one input. Replan the continuation for that root, and let
// both players react to the changed world from the next tick onwards.
function branch(file,frame,dest) {
  const g=read(file);
  if(dest && resolve(dest)===resolve(file))throw Error("Keep the original replay");
  if(!Number.isInteger(frame)||frame<1||
     frame>g.result.firstFrame||!["anchor_v3","hybrid_night2","hybrid"].includes(g.opponent))
    throw Error("Expected a live frame of a fixed-work replay against a Hybrid policy");
  const model=loadRecordedGuide(g);
  const w=new WebAssembly.Instance(new WebAssembly.Module(readFileSync(
    new URL("../viewer/kf_infinity.wasm",import.meta.url)))).exports;
  const game=new Match(w,{...g,record:!!dest},policyFor(g.opponent));
  const assisted=new Planner(w), plain=new Planner(w);
  const guided={...g,model};
  let replacement;
  try {
    while(!game.winner) {
      const b=game.board(),i=game.frames;
      const c=fixedChoice(assisted,b,game.warm,guided);
      const expected=i<frame?g.actions[i]:null;
      if(expected && c.action!==expected[g.seat])throw Error("Guide diverged before branch");
      if(i+1===frame) {
        replacement=fixedChoice(plain,b,game.warm,g).action;
        c.record=assisted.search(replacement,g.depth,g.width);
        c.action=replacement;
      }
      const reply=game.opponentAction();
      if(expected && reply!==expected[1-g.seat])throw Error("Opponent diverged before branch");
      game.step(c,reply);
    }
    const intervention={frame,original:g.actions[frame-1][g.seat],replacement};
    if(dest)saveJSON(dest,{...game.log,version:g.version,depth:g.depth,width:g.width,
      params:g.params,intervention,result:game.result()});
    return {seed:g.seed,seat:g.seat,...intervention,
      before:g.result.outcome,after:game.winner,firstFrame:game.firstFrame,shots:game.shots};
  } finally { assisted.close();plain.close();game.close(); }
}

const args=process.argv.slice(2);
if(args[0]==="--branch" && [3,4].includes(args.length))console.log(JSON.stringify(branch(args[1],Number(args[2]),args[3])));
else if(args[0]==="--explain" && args.length===2)console.log(JSON.stringify(explain(args[1]),null,2));
else if(args[0]==="--review" && args.length===2)console.log(JSON.stringify(review(args[1]),null,2));
else if(args.length>0 && args.length%2===0) {
  const pairs=[];
  for(let i=0;i<args.length;i+=2)pairs.push(args.slice(i,i+2).map(d=>read(resolve(d,"summary.json"))));
  console.log(JSON.stringify(paired(pairs),null,2));
} else throw Error("Use --branch LOG.json FRAME [OUTPUT.json], --explain LOG.json, --review REPLAY_DIR or BASE_DIR GUIDE_DIR [BASE_DIR GUIDE_DIR ...]");
