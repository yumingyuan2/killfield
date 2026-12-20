import { Planner, PARAMS, STAGES, bestOf, legal, observe } from "./infinity.js";

const clock = () => performance.timeOrigin + performance.now();
const p75 = (xs) => xs.sort((a,b) => a-b)[Math.floor(xs.length*.75)];

// No cross-origin isolation, shared memory or native service required. Each
// worker has a private arena and gets only a public position, never a handle.
export class SearchPool {
  constructor(module, wasm) {
    this.module = module;
    this.wasm = wasm;
    this.workers = [];
    this.pending = new Map();
    this.serial = 0;
    this.measurements = [];
  }
  async add() {
    const w = new Worker(new URL("./infinity-worker.js", import.meta.url), {type:"module"});
    this.workers.push(w);
    await new Promise((resolve, reject) => {
      const alarm = setTimeout(()=>reject(Error("Infinity worker failed to initialise")),8000);
      w.onmessage = (e) => {
        if (e.data.ready) {clearTimeout(alarm);resolve();}
        else this.pending.get(e.data.id)?.receive(e.data);
      };
      w.onerror = (e) => {
        clearTimeout(alarm);
        this.workers = this.workers.filter(worker=>worker!==w);
        w.terminate();
        reject(new Error(e.message || "Could not start Infinity Worker"));
      };
      w.postMessage({module:this.module});
    });
  }
  async init() {
    const max = Math.max(1, Math.min(12, (navigator.hardwareConcurrency || 4) - 1));
    // Benchmark both an opening and a short-range eight-round crossfire.
    // These scratch matches are discarded before any live observation.
    const w=this.wasm;
    const h = w.kf_new(4022, 0);
    const crossfire = w.kf_new(1620, 0);
    try {
      for(let f=0;f<8;++f){
        w.kf_set_hybrid_action(crossfire,0,15-f%2);
        w.kf_set_hybrid_action(crossfire,1,17-f%2);
        w.kf_step(crossfire);
      }
      const samplesByScene = [observe(w,h,0,false),observe(w,crossfire,0,false)];
      for (const n of new Set([Math.min(4,max), Math.min(8,max), max])) {
        await Promise.all(Array.from({ length:n-this.workers.length }, () => this.add()));
        const samples = [];
        for (let rep = 0; rep < 8; rep++) {
          const board = samplesByScene[rep%2];
          const t = clock();
          const id = ++this.serial;
          const actions = legal(board);
          await new Promise((resolve) => {
            const alarm = setTimeout(resolve, 600);
            let count = 0;
            this.pending.set(id, {receive: (data) => {
              count += data.rows.length;
              if (count === actions.length) { clearTimeout(alarm); resolve(); }
            }});
            this.distribute(this.workers, { id, board, params:PARAMS, warm:[], stages:[48],
              width:3, deadline:t+550, stop:t+590 }, actions);
          });
          this.pending.delete(id);
          if (rep>=2) samples.push(clock()-t);
        }
        this.measurements.push({ n, ms:p75(samples) });
      }
      const best = this.measurements.reduce((a,b) => b.ms < a.ms*.96 ? b : a);
      while (this.workers.length > best.n) this.workers.pop().terminate();
    } catch (error) {
      this.close();
      throw error;
    } finally { w.kf_free(h); w.kf_free(crossfire); }
    return this;
  }
  distribute(workers, packet, actions) {
    const n = Math.min(workers.length, actions.length);
    // Mix more expensive movement-only searches with inexpensive discarded
    // trigger branches, even when the thread count is an even number.
    const sorted = [...actions.filter((a) => !(a & 1)), ...actions.filter((a) => a & 1).reverse()];
    for (let i=0;i<n;i++) {
      workers[i].postMessage({ ...packet, actions:sorted.filter((_,j)=>j%n===i) });
    }
  }
  close() {
    this.workers.forEach((w)=>w.terminate());
    this.workers.length=0;
    this.pending.clear();
  }
}

// The same ticket and wall-clock deadline are used by Play, Watch and
// the official Chrome arena. A late message can neither change a previous
// decision nor enter a new round.
export class RealTimeSeat {
  constructor(pool, { seat=0, dual=false, native=false, width=3, params=PARAMS, guide=null, frameLimit } = {}) {
    this.frameLimit=frameLimit;
    this.pool=pool;
    this.local=new Planner(pool.wasm);
    this.seat=seat;
    this.dual=dual;
    this.native=native;
    this.width=width;
    this.params=params;
    this.guide=guide;
  }
  start(board, warm=[], end=clock()+40, trace=false) {
    this.cancel();
    const start=clock();
    const pool=this.pool;
    const id=++pool.serial;
    const actions=legal(board);
    const t = this.ticket = { id, start, end, rows:new Map(), count:actions.length, ms:0,
      safe:8, idle:!board[25] || (!board[31] && (!board[7] || board[6]<=1)) };
    if (t.idle) {
      if (trace) {
        this.local.load(board,this.params,warm);
        t.trace=this.local.trace();
      }
      return;
    }
    // G2 runs on the main thread before dispatch. Use the original ticket
    // clock, including the other seat's work, and reserve search time.
    const budget=Math.max(0,Math.min(this.dual?4:9,end-clock()-8));
    const advice=this.guide?.advise(board,this.params,{deadline:performance.now()+budget,frameLimit:this.frameLimit});
    t.advice=advice;
    const params=advice?.params??this.params;
    board=advice?.board??board;
    t.guide=advice?.guide;
    const stages=STAGES.filter((_,i)=>!i || board[6]<0 || STAGES[i-1]<board[6]);
    t.target=stages.at(-1);
    const packet = {id,board,params,warm,width:this.width,stages,
      deadline:Math.min(start+32,end-3), stop:end};
    t.receive=({depth,rows}) => {
      const arrived=clock();
      if (this.ticket !== t || arrived >= end) return;
      let level=t.rows.get(depth);
      if (!level) t.rows.set(depth,level=new Map());
      for (const r of rows) level.set(r[0],r);
      t.ms=arrived-start;
    };
    pool.pending.set(id,t);
    if (this.native) {
      t.abort=new AbortController();
      this.requestNative(t,packet).catch((error) => {
        if (error.name !== "AbortError" && this.ticket===t) t.error=error.message;
      });
    } else {
      const workers=this.dual && pool.workers.length>1 ?
        pool.workers.filter((_,i)=>i%2===this.seat) : pool.workers;
      pool.distribute(workers,packet,actions);
    }
    this.local.load(board,params,warm);
    t.safe=this.local.fallback();
    if (trace) t.trace=this.local.trace();
    t.safeMs=clock()-start;
    // A strict worker policy on a static host should not disable shooting
    // altogether. Keep enough time for the other seat and rendering.
    if (!this.native && !pool.workers.length) {
      const stop=Math.min(start+14,packet.deadline);
      for (const depth of [12,24]) {
        const rows=[];
        for (const action of actions) {
          if (clock()>=stop) break;
          rows.push(this.local.search(action,depth,1));
        }
        if (rows.length) t.receive({depth,rows});
        if (rows.length<actions.length) break;
      }
    }
  }
  async requestNative(t,p) {
    // HTTP and the native pool need room to return the completed layer.
    // Subtract elapsed neural search time before starting the native timer.
    let ms=this.dual?12:26;
    if(t.guide?.visits!==undefined) {
      ms=Math.min(ms,Math.floor(t.end-clock()-10));
      if(ms<1)return;
    }
    const response=await fetch("./api/infinity/search",{
      method:"POST",signal:t.abort.signal,
      headers:{"Content-Type":"application/octet-stream"},
      body:encodeRequest(p.board,p.warm,p.params,96,this.width+2,ms),
    });
    if (!response.ok) throw Error("Infinity native HTTP " + response.status);
    const choice=decodeChoice(await response.arrayBuffer());
    const arrived=clock();
    if (this.ticket===t && arrived<t.end && choice) {
      t.nativeChoice={...choice,ms:arrived-t.start};
    }
  }
  finish() {
    const t=this.ticket;
    if (!t) return {action:8,ms:0,nodes:0,fallback:true};
    this.cancel();
    if (t.idle) return {action:8,ms:0,nodes:0,fallback:false,idle:true,trace:t.trace};
    if (t.nativeChoice) return {...t.nativeChoice,trace:t.trace,guide:t.guide};
    let complete,partial,stage=0;
    for (const d of STAGES) {
      const level=t.rows.get(d);
      if (!level) continue;
      if (!partial) partial=level;
      if (level.size === t.count) {complete=level;stage=d;}
    }
    const set=complete??partial;
    const rows=set?[...set.values()]:[];
    const record=(complete && this.guide?.select?.(rows,t.advice)) || bestOf(rows);
    const nodes=rows.reduce((n,r)=>n+r[3],0);
    const useRecord=record && (complete || (record[8]===0 && record[1]>-9000));
    return {
      action:useRecord ? record[0] : t.safe,record:useRecord ? record : undefined,
      nodes,ms:t.ms||t.safeMs,trace:t.trace,fallback:!complete,error:t.error,
      stage,target:t.target,emergency:!useRecord,guide:t.guide,
    };
  }
  cancel() {
    if (!this.ticket) return;
    this.pool.pending.delete(this.ticket.id);
    this.ticket.abort?.abort();
    this.ticket=null;
  }
  close() { this.cancel(); this.local.close(); }
}

export function encodeRequest(board,warm,params,depth,width,ms) {
  return Float64Array.of(board.length,warm.length,depth,width,ms,...params,...board,...warm);
}

export function decodeChoice(buffer) {
  const a=new Float64Array(buffer);
  if (a.length!==253 || a[0]<0) return null;
  return {action:a[0],nodes:a[1],fallback:!!a[2],record:a.slice(3)};
}
export { clock };
