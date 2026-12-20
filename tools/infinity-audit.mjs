// Independently replay a complete timed batch in the original ranked engine.
// No Infinity code, weights or planner are involved in the physics replay.
// --policy also re-derives every external opponent action from its observation.
import assert from "node:assert/strict";
import { readFileSync, writeFileSync } from "node:fs";
import { createHash } from "node:crypto";
import { resolve } from "node:path";
import { parseArgs } from "node:util";
import { Worker, isMainThread, parentPort, workerData } from "node:worker_threads";
import { policyFor } from "./infinity-arena.mjs";
import { GUIDE_ID } from "../viewer/src/infinity-guide.js";
import { G2_ID } from "../viewer/src/infinity-g2.js";
import { openExhibition, parseExhibition, playExhibition } from "../viewer/src/infinity-view.js";
import { MATCH_FRAMES, decide, render, summarise } from "../viewer/src/infinity-match.js";

const hash = bytes => createHash("sha256").update(bytes).digest("hex");
const viewer = new URL("../viewer/",import.meta.url);
const original = readFileSync(new URL("kf_engine.wasm",viewer));
const read = file => JSON.parse(readFileSync(file,"utf8"));
const replayName = (dir,r) => resolve(dir,r.seed+"-"+r.seat+".json");

function audit(w, log, expected, policy) {
  const {record,session} = parseExhibition(log);
  assert.deepEqual(record.result,expected);
  const {seed,seat,opponent,diagnostics} = record;
  assert.equal(seed,expected.seed);
  assert.equal(seat,expected.seat);
  assert.equal(session.frames.length,expected.frames);
  const h = openExhibition(w,record);
  let outcome, first, firstFrame=0, decisions=0, fallback=0, checked=0;
  let lastDeath=0;
  try {
    const initial=render(w,h);
    const map=hash(initial.slice(138,138+initial[5]*4+12));
    for (const [i,row] of session.frames.entries()) {
      assert.equal(outcome,undefined,"There are actions after settlement");
      const a=render(w,h);
      const alive=a[138+a[5]*4+seat*6+3];
      if (alive) {
        decisions++;
        if (diagnostics[i].fallback) fallback++;
      }
      if (policy) {
        const computed = decide(w,h,1-seat,policy);
        assert.equal(row[1-seat],computed,"Opponent action diverged at tick "+(i+1));
        checked++;
      }
      const flags=playExhibition(w,h,row);
      const b=render(w,h);
      if (flags&16) {
        lastDeath=i+1;
        if (!firstFrame) {
          firstFrame=i+1;
          first=!b[12] ? "double" : b[138+b[5]*4+seat*6+3] ? "win" : "loss";
        }
      }
      if (flags&64) {
        assert.equal(i+1-lastDeath,75,"Invalid post-hit settlement");
        outcome=b[15]===seat ? "win" : b[15]===1-seat ? "loss" : "double";
      }
      if (i+1===MATCH_FRAMES && b[12]===2) outcome="timeout";
    }
    assert.equal(outcome,expected.outcome);
    assert.equal(firstFrame,expected.firstFrame);
    assert.equal(first??null,expected.first);
    assert.equal(decisions,expected.decisions);
    assert.equal(fallback,expected.fallback);
    return {seed,seat,outcome,map,checked,frames:session.frames.length};
  } finally {w.kf_free(h);}
}

function partition({dir,spec,results,verify}) {
  const w=new WebAssembly.Instance(new WebAssembly.Module(original)).exports;
  const policy=verify ? policyFor(spec.opponent) : null;
  return results.map(r => {
    const bytes=readFileSync(replayName(dir,r));
    const log=JSON.parse(bytes);
    try {
      assert.equal(log.opponent,spec.opponent);
      assert.equal(log.adaptive,spec.adaptive);
      assert.equal(log.mode,spec.mode);
      assert.equal(log.frameMs,40);
      assert.equal(!!log.guide,!!spec.guide);
      assert.equal(!!log.g2,!!spec.g2);
      if(spec.guide) {
        assert.equal(log.version,spec.g2?G2_ID:GUIDE_ID);
        assert.ok(log.diagnostics.some(d=>Number.isFinite(d.guide?.v)));
        if(spec.g2)assert.ok(log.diagnostics.some(d=>d.guide?.visits>0));
      }
      return {...audit(w,log,r,policy),sha256:hash(bytes)};
    } catch(e) { throw Error("Game "+r.seed+"-"+r.seat+": "+e.message,{cause:e}); }
  });
}

async function main(){
  const {positionals,values}=parseArgs({allowPositionals:true,options:{
    policy:{type:"boolean"}, threads:{type:"string",default:"4"},
  }});
  if (positionals.length!==1) throw Error("Expected the timed results directory");
  const dir=resolve(positionals[0]);
  const {summary,results,complete,spec,nativeRequests}=read(resolve(dir,"summary.json"));
  assert.ok(complete);
  assert.deepEqual(read(resolve(dir,"manifest.json")),spec);
  assert.equal(hash(original),spec.files["kf_engine.wasm"]);
  assert.equal(spec.frameMs,40);
  assert.equal(spec.hz,25);
  assert.equal(spec.delay,0);
  assert.equal(spec.frameLimit,MATCH_FRAMES);
  if (spec.mode==="web") assert.equal(nativeRequests,0);
  if (spec.guide) for (const extension of [".bin",".json"]) {
    const file="assets/"+(spec.g2?G2_ID:GUIDE_ID)+extension;
    assert.equal(hash(readFileSync(new URL(file,viewer))),spec.files[file]);
  }
  if (spec.g2) {
    const file="assets/infinity_g2_tree.wasm";
    assert.equal(hash(readFileSync(new URL(file,viewer))),spec.files[file]);
  }
  if (spec.formal) {
    assert.equal(spec.mode,"web");
    assert.equal(spec.adaptive,true);
    assert.equal(spec.games,({anchor_v3:400,laika:100})[spec.opponent]);
  }
  if (values.policy && spec.files["assets/"+spec.opponent+".bin"]) {
    for (const extension of [".bin",".json"]) {
      const file="assets/"+spec.opponent+extension;
      assert.equal(hash(readFileSync(new URL(file,viewer))),spec.files[file]);
    }
  }
  assert.equal(results.length,spec.games);
  assert.equal(new Set(spec.seeds).size*2,spec.games);
  assert.deepEqual(results.map(r=>[r.seed,r.seat]),spec.seeds.flatMap(seed=>[[seed,0],[seed,1]]));
  const n=Math.min(results.length,Number(values.threads));
  if (!Number.isInteger(n)||n<1||n>32) throw Error("Invalid thread count");
  const chunks=await Promise.all(Array.from({length:n},(_,i)=>new Promise((ok,fail)=>{
    const worker=new Worker(new URL(import.meta.url),{workerData:{
      spec,dir,verify:!!values.policy,results:results.filter((_,j)=>j%n===i)
    }});
    worker.on("message",ok);
    worker.on("error",fail);
    worker.on("exit",c=>{if(c)fail(Error("Worker exited "+c));});
  })));
  const games=chunks.flat().sort((a,b)=>a.seed-b.seed||a.seat-b.seat);
  const maps=new Set();
  let opponentActions=0;
  for (let i=0;i<games.length;i+=2) {
    const left=games[i],right=games[i+1];
    assert.equal(left.map,right.map);
    maps.add(left.map);
    opponentActions+=left.checked+right.checked;
  }
  const totals=summarise(results);
  for (const k of ["total","win","loss","timeout","double","frames","decisions","fallback","winRate"]) {
    assert.equal(totals[k],summary[k]);
  }
  assert.equal(maps.size,spec.games/2);
  const audit={engine:hash(original),maps:maps.size,opponentActions,games:games.length,frames:summary.frames,
    wins:summary.win,winRate:summary.winRate,opponent:spec.opponent};
  writeFileSync(resolve(dir,"audit.json"),JSON.stringify({audit,games})+"\n");
  console.log(JSON.stringify(audit));
}

if (isMainThread) await main();
else parentPort.postMessage(partition(workerData));
