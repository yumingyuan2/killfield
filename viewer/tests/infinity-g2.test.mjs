import test from "node:test";
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {InfinityG2,G2_ID} from "../src/infinity-g2.js";
import {features} from "../src/infinity-guide.js";
import {loadG2} from "../../tools/infinity-g2-train-tree.mjs";
import {observe,legal,PARAMS} from "../src/infinity.js";
import {RealTimeSeat,clock} from "../src/infinity-runtime.js";

const read=file=>readFileSync(new URL("../"+file,import.meta.url));
const w=new WebAssembly.Instance(new WebAssembly.Module(read("kf_infinity.wasm"))).exports;
const model=loadG2();
const sum=xs=>xs.reduce((a,b)=>a+b,0);
function fresh(fn) {
  const h=w.kf_new(1620,0);
  try { fn(h,observe(w,h,0)); } finally { w.kf_free(h); }
}

test("G2 reproduces all 64 PyTorch outputs and rejects a truncated network",()=>{
  const manifest=JSON.parse(read("assets/"+G2_ID+".json"));
  const out=model.forward(Float32Array.from({length:239},(_,i)=>(i%17-8)/8));
  assert.equal(out.length,64);
  assert.ok(out.every((y,i)=>Math.abs(y-manifest.probe[i])<1e-4));
  assert.throws(()=>new InfinityG2(manifest,model.weights.slice(1)));
});

test("G2 observes both seats before input, respects triggers, and simulates joint fire",()=>fresh((h,b)=>{
  const original=b.slice();
  const z=model.sim.input(b);
  assert.deepEqual(z.slice(0,203),features(b));
  assert.equal(z.length,239);
  assert.ok(z.slice(203).every(x=>x>=-1&&x<=1));
  const prediction=model.sim.step(b,15,17);
  const a=model.advise(b,PARAMS,{visits:12});
  w.kf_set_hybrid_action(h,1,17);
  assert.deepEqual(model.advise(observe(w,h,0),PARAMS,{visits:12}),a);
  assert.deepEqual(b,original);
  assert.deepEqual(a.board.slice(0,12),original.slice(0,12));
  assert.deepEqual(a.board.slice(22),original.slice(22));
  assert.ok(Math.abs(sum(a.board.slice(12,21))-1)<1e-6);
  w.kf_set_hybrid_action(h,0,15);
  w.kf_step(h);
  const actual=observe(w,h,0);
  assert.equal(actual[7],2);
  assert.deepEqual(prediction.slice(22,34),actual.slice(22,34));
  assert.deepEqual(prediction.slice(35,44),actual.slice(35,44));
  const root=model.node(actual);
  for(const edges of [root.own,root.enemy]) {
    assert.equal(edges.length,9);
    assert.ok(edges.every(e=>!(e.a&1)));
  }
  for(const side of [0,1]) {
    const obs=observe(w,h,side);
    assert.deepEqual(legal(model.advise(obs,PARAMS).board),legal(obs));
  }
  assert.throws(()=>model.sim.step(b,18,0));
}));

test("Simultaneous PUCT backs up visits and zero-sum values, never samples during review",()=>fresh((_,b)=>{
  const a=model.search(b,64),c=model.search(b,64);
  assert.deepEqual(a.policy,c.policy);
  assert.deepEqual(a.reply,c.reply);
  assert.equal(a.visits,64);
  assert.ok(a.expanded>0&&a.depth>1&&a.depth<=7);
  assert.ok(Math.abs(a.value)<=1);
  for(const k of ["own","enemy"])assert.equal(sum(a.root[k].map(e=>e.n)),64);
  assert.ok(Math.abs(sum(a.root.own.concat(a.root.enemy).map(e=>e.w)))<1e-6);
  assert.ok(Math.abs(sum(a.policy)-1)<1e-6 && Math.abs(sum(a.reply)-1)<1e-6);
  const deadline=model.search(b,8,Infinity,null,b[4]+1);
  assert.equal(deadline.value,0);
  assert.equal(deadline.depth,1);
  b[31]=0;
  assert.equal(model.node(b).v,1);
  assert.deepEqual(model.advise(b,PARAMS),{board:b,params:PARAMS});
  b[25]=0;
  assert.equal(model.node(b).v,0);
}));

test("Re-ranking only changes viable close scores and ignores expired tickets",()=>fresh((_,b)=>{
  const row=(id,score,hit=0)=>[id,score,12,1,0,0,0,0,hit];
  const bonus=Float64Array.from({length:18},(_,a)=>a*2);
  const top=row(0,5),safe=row(2,4.9);
  assert.equal(model.select([top,row(8,4.95,1),safe,row(12,3)],{bonus}),safe);
  assert.equal(model.select([top,row(8,4.95,1),row(12,3)],{bonus}),top);
  const pool={wasm:w,serial:0,pending:new Map(),workers:[{}],distribute(){}};
  const seat=new RealTimeSeat(pool,{guide:model});
  try {
    seat.start(b,[],clock()-1);
    const {safe:fallback,receive}=seat.ticket;
    receive({depth:96,rows:legal(b).map(a=>row(a,1000))});
    const decision=seat.finish();
    assert.equal(decision.action,fallback);
    assert.equal(decision.guide.visits,0);
    assert.equal(decision.emergency,true);
  } finally { seat.close(); }
}));

test("Native requests deduct G2 time and avoid dispatching expired work",async t=>{
  const calls=[];
  t.mock.method(globalThis,"fetch",async (_,opts)=>{
    calls.push(opts.body[4]);
    return {ok:true,arrayBuffer:async()=>new Float64Array([-1]).buffer};
  });
  const native=new RealTimeSeat({wasm:w,pending:new Map()},{guide:model,native:true});
  const packet={board:[],warm:[],params:PARAMS};
  const ticket={guide:{visits:12},abort:new AbortController(),end:clock()+22};
  try{
    await native.requestNative(ticket,packet);
    await native.requestNative({...ticket,end:clock()-1},packet);
    assert.equal(calls.length,1);
    assert.ok(calls[0]>0&&calls[0]<=12);
  }finally{native.close();}
});
