// Offline coordinate search. Never writes a build, a checkpoint, browser
// storage, or live parameters. Results need an explicit source review.
import { resolve } from "node:path";
import { readFileSync } from "node:fs";
import { createHash } from "node:crypto";
import { parseArgs } from "node:util";
import { fileURLToPath } from "node:url";
import { PARAMS, VERSION } from "../viewer/src/infinity.js";
import { runBatch, saveJSON } from "./infinity-arena.mjs";

const keys = ["offense", "danger", "ammo", "approach"];

export function candidates(base, radius) {
  const result = [{name:"current", params:[...base]}];
  for (const [i, key] of keys.entries()) {
    for (const sign of [-1,1]) {
      const params = [...base];
      params[i] = Math.min(4, Math.max(.1, +(params[i]*(1+radius*sign)).toFixed(4)));
      result.push({name:key+(sign<0?"-down":"-up"), params});
    }
  }
  return result;
}

export function rank(a,b) {
  // All games count. Prefer an unchanged build on an equal number of wins.
  return b.win-a.win || Number(b.name==="current")-Number(a.name==="current") ||
    a.loss-b.loss || a.name.localeCompare(b.name);
}

export async function suggest(options) {
  const wasm = readFileSync(new URL("../viewer/kf_infinity.wasm",import.meta.url));
  const engineSha256 = createHash("sha256").update(wasm).digest("hex");
  const {dir,seed,maps,radius,validation,opponent,depth,width,threads} = options;
  const trial = async (run, sample, offset, stage) => {
    const adaptive = run.adaptive !== false;
    const batch = await runBatch({
      maps:sample, seed:offset, opponent, threads, depth, width, seat:"both", adaptive, record:false,
      dir:resolve(dir,stage,run.name), params:run.params, quiet:true, silent:true,
    }, wasm);
    const {total, win, loss, double, timeout, winRate} = batch.summary;
    console.log(stage,run.name,run.params.join(","),win+"/"+total,(winRate*100).toFixed(1)+"%");
    return {...run,adaptive,total,win,loss,double,timeout,winRate};
  };
  const runs = candidates(PARAMS,radius);
  const training = [];
  const checks = [];
  for (const run of runs) training.push(await trial(run,maps,seed,"development"));
  const candidate = training.slice().sort(rank)[0];
  // Include a hand-written non-adaptive control. Never select it as a
  // promotion switch and keep all samples separate from Chrome results.
  const verify = [runs[0],{name:"fixed",params:[...PARAMS],adaptive:false}];
  if (candidate.name!=="current") verify.push({name:candidate.name, params:candidate.params});
  for (const r of verify) checks.push(await trial(r,validation,seed+maps,"validation"));
  const review = {
    mode:"offline-suggestion", version:VERSION, engineSha256, manualReview:true, applied:false,
    axes:keys, options, training, candidate:candidate.name, checks,
    recommended:checks.filter(r=>r.adaptive).sort(rank)[0].params,
  };
  const file = resolve(dir,"suggestion.json");
  saveJSON(file,review);
  console.log("For manual review only:",file);
  return review;
}

if (process.argv[1] && resolve(process.argv[1])===fileURLToPath(import.meta.url)) {
  const {values:v}=parseArgs({options:{
    maps:{type:"string",default:"12"},validation:{type:"string",default:"24"},
    seed:{type:"string",default:"610000"},threads:{type:"string",default:"8"},
    width:{type:"string",default:"2"},depth:{type:"string",default:"24"},
    radius:{type:"string",default:"0.28"},opponent:{type:"string",default:"anchor_v3"},
    dir:{type:"string",default:"outputs/infinity/suggestions"},
  }});
  for (const [key,min,max] of [["maps",1,10000],["validation",1,10000],["threads",1,32],
    ["width",1,64],["depth",1,192],["seed",0,4294947295]]) {
    if (!Number.isInteger(+v[key]) || +v[key]<min || +v[key]>max) throw Error("Invalid "+key);
    v[key]=+v[key];
  }
  v.radius=+v.radius;
  if (!(v.radius>0&&v.radius<1)) throw Error("Expected 0 < radius < 1");
  await suggest(v);
}
