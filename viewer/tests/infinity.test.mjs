import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { createHash } from "node:crypto";
import { ACTIONS, PARAMS, Planner, bestOf, legal, observe, warmPlan } from "../src/infinity.js";
import { Match, FORMAT, MATCH_FRAMES, render, summarise } from "../src/infinity-match.js";
import { RealTimeSeat, clock } from "../src/infinity-runtime.js";
import { openExhibition, parseExhibition, playExhibition } from "../src/infinity-view.js";
import { readObservation } from "../src/ranked.js";
import { candidates, rank } from "../../tools/infinity-suggest.mjs";

const load = name => readFileSync(new URL("../"+name+".wasm", import.meta.url));
const instantiate = data => new WebAssembly.Instance(new WebAssembly.Module(data),{}).exports;
const ranked = load("kf_engine");
const old = instantiate(ranked);
const w = instantiate(load("kf_infinity"));

test("Infinity keeps the published engine, both seats, Laika, scores and observations intact", () => {
  assert.equal(createHash("sha256").update(ranked).digest("hex").slice(0,16),"7aea2a29bef93c63");
  for (const [seed,mask] of [[3,0],[425100,2],[915525,1],[0xf1324800,0]]) {
    const a = old.kf_new(seed,mask), b = w.kf_new(seed,mask);
    try {
      for (let f=0;f<310;f++) {
        if (f%31===0) for (const i of [0,1]) {
          assert.deepEqual(readObservation(w,b,i).observation, readObservation(old,a,i).observation);
        }
        for (const i of [0,1]) {
          observe(w,b,i);
          if (!(mask & (1<<i))) {
            const action = (f*7+i*3+Math.floor(f/11))%18;
            old.kf_set_hybrid_action(a,i,action);
            w.kf_set_hybrid_action(b,i,action);
          }
        }
        assert.equal(w.kf_step(b),old.kf_step(a));
        assert.deepEqual(render(w,b),render(old,a));
      }
    } finally { old.kf_free(a); w.kf_free(b); }
  }
});

test("A new search cannot read the other side's queued buttons or inherit a previous game", () => {
  const h=w.kf_new(425104,0);
  const planner=new Planner(w);
  try {
    const board=observe(w,h,0);
    assert.deepEqual([...legal(board)].sort((a,b)=>a-b),Array.from({length:18},(_,i)=>i));
    for (const a of ACTIONS) {
      w.kf_set_hybrid_action(h,1,a);
      assert.deepEqual(observe(w,h,0),board);
    }
    planner.load(board);
    const records=ACTIONS.map(a=>planner.search(a,24,2));
    assert.ok(records.every(r=>r[0]>=0 && r[0]<18 && Number.isFinite(r[1])));
    const chosen=bestOf(records);
    assert.ok(warmPlan(chosen).every(m=>Number.isInteger(m)&&m<9&&m>=0));
    assert.equal(warmPlan(chosen).length,chosen[2]-1);
    planner.load(board);
    assert.deepEqual(planner.search(chosen[0],24,2),chosen);
    w.kf_set_hybrid_action(h,0,15);
    w.kf_step(h);
    const next=observe(w,h,0);
    assert.equal(legal(next).length,9);
    planner.load(next);
    assert.equal(planner.trace()[0],next[7]);
    assert.equal(planner.fallback()%2,0);
  } finally { planner.close(); w.kf_free(h); }
});

test("Worker tickets discard late or stale packets and keep a current-frame fallback", () => {
  const h=w.kf_new(5223,0);
  const pool={serial:0,pending:new Map(),workers:[{}],wasm:w,distribute(){}};
  const pilot=new RealTimeSeat(pool);
  try {
    const b=observe(w,h,1);
    pilot.start(b,[],clock()-1);
    const late=pilot.ticket;
    const fake = {depth:96,rows:ACTIONS.map(a=>[a,100+a,96,10])};
    late.receive(fake);
    assert.equal(late.rows.size,0);
    const fallback=pilot.finish();
    assert.equal(fallback.action,late.safe);
    assert.equal(fallback.fallback,true);
    pilot.start(b,[],clock()+5000);
    late.receive(fake);
    assert.equal(pilot.ticket.rows.size,0);
    pilot.ticket.receive({depth:12,rows:ACTIONS.map(a=>[a,20-a,12,5])});
    pilot.ticket.receive({depth:96,rows:[[8,900,96,50]]});
    const complete=pilot.finish();
    assert.equal(complete.action,0);
    assert.equal(complete.fallback,false);
    assert.equal(pool.pending.size,0);
  } finally { pilot.close(); w.kf_free(h); }
});

test("All 750 live frames count, including a timed-out match and a late kill's full settlement", () => {
  const game = new Match(w,{seed:519,seat:0,record:true,opponent:"anchor_v3"},null);
  const idle={action:8,nodes:0,ms:0};
  try {
    while(!game.winner) {
      game.board();
      game.step(idle,8);
    }
    assert.equal(game.frames,MATCH_FRAMES);
    assert.equal(game.winner,"timeout");
    const result=game.result();
    const record={...game.log,result};
    const parsed=parseExhibition(record);
    const h=openExhibition(w,parsed.record);
    try {
      for (const row of parsed.session.frames) playExhibition(w,h,row);
      assert.deepEqual(render(w,h),render(w,game.handle));
    } finally {w.kf_free(h);}
    const results=["win","loss","double","timeout"].map(outcome=>({...result,outcome}));
    assert.equal(summarise(results).winRate,.25);
    assert.throws(()=>parseExhibition({...record,seat:2}));
    assert.throws(()=>parseExhibition({...record,format:"unknown"}));
    assert.throws(()=>parseExhibition({...record,actions:[[18,0]],diagnostics:[record.diagnostics[0]]}));
    assert.throws(()=>parseExhibition({...record,diagnostics:[]}));
    assert.equal(record.format,FORMAT);
  } finally { game.close(); }
  // Find a short deterministic self-ricochet. Move the counter to 749
  // only after it is known a shot will actually land on the next frame.
  const make=()=>new Match(w,{seed:12,seat:1,opponent:"anchor_v3"},null);
  const sample=make();
  const fire = game => {game.board(); game.step({...idle,action:game.frames===0?9:8},8);};
  let first;
  try {
    while(!sample.first&&!sample.winner) fire(sample);
    first=sample.firstFrame;
    assert.ok(first>1);
  } finally {sample.close();}
  const late=make();
  try {
    while(late.frames<first-1)fire(late);
    late.frames=MATCH_FRAMES-1;
    fire(late);
    assert.equal(late.winner,null);
    while(!late.winner)fire(late);
    assert.equal(late.frames,MATCH_FRAMES+75);
    assert.notEqual(late.winner,"timeout");
  } finally {late.close();}
});

test("Offline suggestions are separated from the frozen settings",()=>{
  const before=[...PARAMS];
  const runs=candidates(PARAMS,.3);
  assert.equal(runs.length,9);
  assert.deepEqual(PARAMS,before);
  assert.equal(rank({name:"current",win:1,loss:1},{name:"other",win:1,loss:1}),-1);
});
