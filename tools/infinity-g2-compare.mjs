// Score both frozen networks on identical real positions. Observe every frame
// to reconstruct the in-round public history, including frames outside contact.
import {readFileSync,writeFileSync,mkdirSync} from "node:fs";
import {resolve} from "node:path";
import {loadGuide} from "./infinity-arena.mjs";
import {loadG2} from "./infinity-g2-train-tree.mjs";
import {observe} from "../viewer/src/infinity.js";
import {openExhibition,playExhibition} from "../viewer/src/infinity-view.js";
import {GUIDE_ID} from "../viewer/src/infinity-guide.js";
import {G2_ID} from "../viewer/src/infinity-g2.js";
import {render} from "../viewer/src/infinity-match.js";

const read=file=>JSON.parse(readFileSync(file,"utf8"));
const sigmoid=x=>1/(1+Math.exp(-x));
const w=new WebAssembly.Instance(new WebAssembly.Module(
  readFileSync(new URL("../viewer/kf_infinity.wasm",import.meta.url)))).exports;
const g1=loadGuide(),g2=loadG2();
const bucket=()=>({frames:0,death24:0,g1MeanRisk:0,g2MeanRisk:0,g1Death24:0,g2Death24:0,
  g1Outcome:0,g2Outcome:0,g2Death8:0,g2Fire3:0,fire3:0,g2MeanFire3:0,death8:0});
function brier(z,outcome) {
  const logits=z.slice(36,40), max=Math.max(...logits);
  const p=Array.from(logits,v=>Math.exp(v-max));
  const s=p.reduce((a,b)=>a+b);
  return p.reduce((a,b,i)=>a+(b/s-Number(i===outcome))**2,0);
}
function report(b) {
  const a={frames:b.frames};
  for(const k in b)if(k!=="frames")a[k]=b.frames?b[k]/b.frames:null;
  return a;
}

function score(r,buckets) {
  const {seat,result}=r;
  const h=openExhibition(w,r);
  const label=["win","loss","double","timeout"].indexOf(result.outcome);
  const decisions=[], shots=[];
  let death=Infinity;
  let contact=null,still=0,empty=0,close=0,preShot=false;
  try {
    for(let t=0;t<r.actions.length;t++) {
      const b=observe(w,h,seat,r.adaptive);
      if(b[25]&&b[31]) {
        const d=Math.hypot(b[22]-b[28],b[23]-b[29])/b[3];
        if(d<1) {
          if(contact===null) {
            contact=t;
            preShot=shots.length>0 && t-shots.at(-1)<=12;
          }
          close++;
          still+=Number(b[8]>=3);
          empty+=Number(!b[26]);
        }
        const x=g2.sim.input(b);
        const a=g1.forward(x.subarray(0,203)),c=g2.forward(x);
        const p1=sigmoid(a[40]),p2=sigmoid(c[42]);
        const risk=r.diagnostics[t].guide?.risk;
        if(!Number.isFinite(risk)||Math.abs((r.version===G2_ID?p2:p1)-risk)>1e-5)
          throw Error("Reconstructed pre-input observation diverged at "+[r.seed,seat,t]);
        decisions.push({t,d,p1,p2,b1:brier(a,label),b2:brier(c,label),risk8:sigmoid(c[40]),fire3:sigmoid(c[44])});
      }
      const before=w.kf_infinity_shots(h,seat);
      const flags=playExhibition(w,h,r.actions[t]);
      if(flags&16) {
        const buf=render(w,h);
        if(!buf[138+buf[5]*4+6*seat+3])death=Math.min(death,t+1);
      }
      if(w.kf_infinity_shots(h,seat)>before)shots.push(t);
    }
    if((label===1||label===2)!==Number.isFinite(death))throw Error("Death label mismatch");
    for(const {t,d,p1,p2,b1,b2,risk8,fire3} of decisions) {
      const y=Number(death<=t+24),z=Number(death<=t+8);
      const f=Number(shots.some(s=>s>=t&&s<t+3&&s<decisions.length));
      const approaching=contact!==null && t<contact && t>=contact-12;
      for(const b of [buckets.all,d<1?buckets.near:null,approaching?buckets.approach:null].filter(Boolean)) {
        b.frames++;b.death24+=y;b.death8+=z;b.fire3+=f;
        b.g1MeanRisk+=p1;b.g2MeanRisk+=p2;b.g2MeanFire3+=fire3;
        b.g1Death24+=(p1-y)**2;b.g2Death24+=(p2-y)**2;
        b.g1Outcome+=b1;b.g2Outcome+=b2;
        b.g2Death8+=(risk8-z)**2;b.g2Fire3+=(fire3-f)**2;
      }
    }
    const lead=decisions.find(x=>x.t===death-6);
    return {seed:r.seed,seat,actionFrames:decisions.length,outcome:result.outcome,contact,close,still,empty,
      preShot,shots,death,lead};
  } finally {w.kf_free(h);}
}

const [left,right,dest]=process.argv.slice(2);
if(!dest)throw Error("Usage: G1_DIR G2_DIR REPORT_DIR");
mkdirSync(dest,{recursive:true});
const merged={all:bucket(),near:bucket(),approach:bucket()};
const paired=new Map();
for(const [dir,version] of [[left,GUIDE_ID],[right,G2_ID]]) {
  const summary=read(resolve(dir,"summary.json"));
  if(summary.version!==version||summary.complete===false)throw Error("Expected finished G1 then G2");
  for(const row of summary.results) {
    const key=row.seed+"-"+row.seat;
    const game=read(resolve(dir,key+".json"));
    if(game.version!==version||game.result.outcome!==row.outcome)throw Error("Wrong recording");
    const pair=paired.get(key)??{opponent:game.opponent};
    if(game.opponent!==pair.opponent||pair[version])throw Error("Invalid matchup");
    pair[version]=score(game,merged);
    paired.set(key,pair);
  }
}
const games=Array.from(paired.values());
if(games.some(g=>!g[GUIDE_ID]||!g[G2_ID]))throw Error("Unpaired trajectories");
const metrics={games:games.length*2,all:report(merged.all),near:report(merged.near),
  approach:report(merged.approach)};
writeFileSync(resolve(dest,"predictions.json"),JSON.stringify(metrics,null,2)+"\n");
writeFileSync(resolve(dest,"contacts.json"),JSON.stringify(games)+"\n");
console.log(JSON.stringify(metrics));
g2.sim.close();
