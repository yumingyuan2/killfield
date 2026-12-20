import test from "node:test";
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {features, InfinityGuide, GUIDE_ID, INPUTS} from "../src/infinity-guide.js";
import {ACTIONS, observe, PARAMS, legal, Planner} from "../src/infinity.js";
import {RealTimeSeat,clock} from "../src/infinity-runtime.js";
import {fixedChoice,loadGuide} from "../../tools/infinity-arena.mjs";

const read=path=>readFileSync(new URL("../"+path,import.meta.url));
const w=new WebAssembly.Instance(new WebAssembly.Module(read("kf_infinity.wasm"))).exports;
const model=loadGuide();

test("G1 web inference agrees with the PyTorch export and rejects invalid layouts",()=>{
  const meta=JSON.parse(read("assets/"+GUIDE_ID+".json"));
  const x=Float32Array.from({length:INPUTS},(_,i)=>(i%17-8)/8);
  const z=model.forward(x);
  assert.equal(z.length,42);
  assert.ok(z.every((v,i)=>Math.abs(meta.probe[i]-v)<1e-4));
  assert.throws(()=>new InfinityGuide(meta,model.weights.slice(1)));
  assert.throws(()=>new InfinityGuide({...meta,id:"other"},model.weights));
});

test("Both seats get only public features, and the guide changes no physical facts",()=>{
  const h=w.kf_new(1620,0);
  try{
    for(let t=0;t<12;t++) {
      for(const s of [0,1]) {
        const board=observe(w,h,s), original=board.slice();
        const x=features(board);
        assert.equal(x.length,203);
        assert.ok(x.every(Number.isFinite));
        for(let i=0;i<board[7];i++) assert.equal(Math.abs(x[63+i*14]),1);
        assert.ok(x.slice(63+board[7]*14).every(v=>!v));
        const a=model.advise(board,PARAMS);
        w.kf_set_hybrid_action(h,1-s,17);
        assert.deepEqual(model.advise(observe(w,h,s),PARAMS),a);
        assert.deepEqual(board,original);
        assert.deepEqual(legal(a.board),legal(board));
        assert.deepEqual(a.board.slice(0,12),board.slice(0,12));
        assert.deepEqual(a.board.slice(22),board.slice(22));
        assert.ok(Math.abs(a.board.slice(12,21).reduce((p,q)=>p+q)-1)<1e-6);
        assert.ok(a.params.every((v,i)=>Math.abs(v/PARAMS[i]-1)<.2));
        if(board[31]&&board[25]) assert.ok(Math.abs(a.guide.v)<=1 && a.guide.risk>=0 && a.guide.risk<=1);
        board[31]=0;
        assert.deepEqual(model.advise(board,PARAMS),{board,params:PARAMS});
      }
      for(const s of [0,1])w.kf_set_hybrid_action(h,s,15+2*s-t%2);
      w.kf_step(h);
    }
  }finally{w.kf_free(h);}
});

test("G1 influences real searched actions while retaining the same root set and timeout fallback",()=>{
  const pure=new Planner(w), guided=new Planner(w);
  let changed=0,packet;
  const pool={wasm:w,serial:0,pending:new Map(),workers:[{}],distribute(_,p){packet=p;}};
  const pilot=new RealTimeSeat(pool,{guide:model});
  try{
    for(let seed=8100000;seed<8100024;seed++){
      const h=w.kf_new(seed,0);
      try{
        const b=observe(w,h,seed%2);
        const opts={depth:24,width:2,params:PARAMS};
        const a=fixedChoice(pure,b,[],opts);
        const c=fixedChoice(guided,b,[],{...opts,model});
        assert.ok(legal(b).includes(c.action));
        changed+=Number(c.action!==a.action);
        if(seed===8100000){
          pilot.start(b,[],clock()-1);
          assert.deepEqual(packet.params,c.guide.params);
          const safe=pilot.ticket.safe;
          pilot.ticket.receive({depth:96,rows:ACTIONS.map(i=>[i,999,96,1])});
          const fallback=pilot.finish();
          assert.equal(fallback.action,safe);
          assert.equal(fallback.emergency,true);
          assert.deepEqual(fallback.guide,c.guide);
        }
      }finally{w.kf_free(h);}
    }
    assert.ok(changed>0);
  }finally{pure.close();guided.close();pilot.close();}
});
