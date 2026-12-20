// Publish a complete, hash-matched G2 artifact set to the desktop viewer.
// The previous generation and the ranked engine are never written.
import {readFileSync,writeFileSync,renameSync} from "node:fs";
import {resolve} from "node:path";
import {createHash} from "node:crypto";
import {G2_ID,InfinityG2} from "../viewer/src/infinity-g2.js";
const read=name=>readFileSync(resolve("outputs/infinity/g2",name));
const sha=bytes=>createHash("sha256").update(bytes).digest("hex");
const payload=read(G2_ID+".bin"),wasm=read("tree.wasm"),manifest=read(G2_ID+".json");
const meta=JSON.parse(manifest);
if(meta.stage!==G2_ID || sha(payload)!==meta.sha256 || sha(wasm)!==meta.physics)
  throw Error("Incomplete G2 artifact set");
const model=new InfinityG2(meta,new Float32Array(payload.buffer,payload.byteOffset,payload.length/4),
  new WebAssembly.Module(wasm));
const result=model.forward(Float32Array.from({length:239},(_,i)=>(i%17-8)/8));
const err=Math.max(...result.map((v,i)=>Math.abs(v-meta.probe[i])));
if(!(err<1e-4))throw Error("Inconsistent PyTorch export");
const files=[["infinity_g2_tree.wasm",wasm],[G2_ID+".bin",payload],[G2_ID+".json",manifest]];
const dest=name=>resolve("viewer/assets",name);
const tmp=name=>dest(name)+"."+process.pid+".tmp";
for(const [name,bytes] of files)writeFileSync(tmp(name),bytes);
for(const [name] of files)renameSync(tmp(name),dest(name));
console.log("Published",G2_ID,meta.sha256,"max inference error",err);
