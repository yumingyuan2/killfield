import {features, INPUTS} from "./infinity-guide.js";

export const G2_INPUTS=INPUTS+36;

// A single scratch scene. Public Float64 snapshots are the only boundary
// between the real game and simulation. Nothing points into the live engine.
export class Rollout {
  constructor(module) {
    this.w=new WebAssembly.Instance(module).exports;
    this.p=this.w.g2_new();
  }
  load(board) {
    const {p,w}=this;
    if(!p||board.length>384)throw Error("Invalid G2 position");
    new Float64Array(w.memory.buffer,w.g2_input(p),board.length).set(board);
    if(!w.g2_load(p,board.length))throw Error("Invalid G2 public board");
  }
  advance(a,b,frames=1) {
    const {p,w}=this;
    const n=w.g2_step(p,a,b,frames);
    if(!n)throw Error("Invalid G2 joint move");
    return new Float64Array(w.memory.buffer,w.g2_input(p),n).slice();
  }
  step(board,a,b,frames=1) {
    this.load(board);
    return this.advance(a,b,frames);
  }
  input(board,loaded=false) {
    if(!loaded)this.load(board);
    const out=new Float32Array(G2_INPUTS);
    out.set(features(board));
    const ptr=this.w.g2_probes(this.p);
    out.set(new Float64Array(this.w.memory.buffer,ptr,36),INPUTS);
    return out;
  }
  close() {
    if(this.p)this.w.g2_free(this.p);
    this.p=0;
  }
}
