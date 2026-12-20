// Audit paired action replays without rerunning a controller.
// Usage: node tools/infinity-inspect.mjs outputs/infinity/dev [seed-seat]
import { readFileSync as read, readdirSync } from "node:fs";
import { join } from "node:path";
import { observe } from "../viewer/src/infinity.js";
import { createOpponent, render, FORMAT } from "../viewer/src/infinity-match.js";

const {instance:{exports:w}} = await WebAssembly.instantiate(read(new URL("../viewer/kf_infinity.wasm", import.meta.url)));
const [dir, filter] = process.argv.slice(2);
const sides = [[],[]], causes = {}, endings = [];
const rotate = (x) => ((x+900)%360)-180;
const fmt = (x) => x.toFixed(2);
const movement = Array.from({length:9},(_,i)=> ["BL","B·","BR","·L","··","·R","FL","F·","FR"][i]);
const btn = (a) => a<0 ? "-- " : movement[a>>1]+(a%2?"*":" ");
const mean = (xs) => xs.reduce((a,b)=>a+b,0)/(xs.length || 1);
for (const file of readdirSync(dir).filter(x => /^\d+-[01]\.json$/.test(x) && (!filter || x.startsWith(filter)))) {
  const {seed,seat,opponent,actions,diagnostics,result,format} = JSON.parse(read(join(dir,file)));
  if(format !== FORMAT) continue;
  const other = 1-seat;
  const h = w.kf_new(seed,opponent==="laika"?1<<other:0);
  createOpponent(w,h,opponent,other);
  if(filter) console.log(file,result?.outcome, "frame · movement · ammo · pos/angle · distance · aim errors · chance · risk · event");
  let last=0, first=null;
  const shots = new Map();
  for(let i=0;i<actions.length;i++) {
    const b = observe(w,h,seat), s=b[3];
    const [x,y,r] = b.slice(22,25), [u,v,a] = b.slice(28,31);
    const d=Math.hypot(x-u,y-v)/s;
    const target=Math.atan2(v-y,u-x)*180/Math.PI+90;
    const angles=[Math.abs(rotate(target-r)),Math.abs(rotate(target+180-a))];
    const act=actions[i], info=diagnostics[i]??{};
    for(const k of [0,1]) if(act[k]>=0) w.kf_set_hybrid_action(h,k,act[k]);
    const flags=w.kf_step(h);
    const buf=render(w,h);
    if(!first && (flags&2)){
      const after=observe(w,h,seat);
      for(let j=0;j<after[7];j++) {
        const [id,owner] = after.slice(34+j*10);
        if(id<=last)continue;
        const shot={id,d,angle:angles[owner],owner,f:i,ammo:b[26+owner*6],p:info.chance??0};
        shots.set(id,shot);sides[owner].push(shot);last=id;
      }
    }
    if (filter && (!first || flags&16) && (i%Number(process.env.EVERY||1)===0 || flags&26)) {
      console.log(i, btn(act[seat]),btn(act[other]),b[26],b[32],
        fmt(x/s),fmt(y/s),Math.round(r),"/",fmt(u/s),fmt(v/s),Math.round(a),fmt(d),
        ...angles.map(Math.round),fmt(info.chance||0),fmt(info.risk||0),flags&16?"HIT":flags&2?"FIRE":"");
    }
    if ((flags&16) && !first) {
      const who=w.kf_infinity_hits?.(h);
      const victim=buf[138+(buf[5]|0)*4+seat*6+3]?1:0;
      const cause=who?(who&(1<<((victim^seat)*3))?"self":"enemy"):"unknown";
      const key=(victim?"win":"loss")+"-"+cause;
      causes[key]=(causes[key]??0)+1;
      const gone=observe(w,h,seat);
      const ids=new Set(Array.from({length:gone[7]},(_,j)=>gone[34+j*10]));
      for(let j=0;j<b[7];j++) {
        const id=b[34+j*10], shot=shots.get(id);
        if(ids.has(id)||!shot||b[40+j*10]<=1)continue;
        shot.hit=victim!==shot.owner;shot.t=i-shot.f;shot.self=!shot.hit;
      }
      endings.push({key,d,ammo:b[26],enemy:b[32],i});
      first=key;
    }
    if (flags&64 && result) {
      const outcome=buf[15]===seat?"win":buf[15]===other?"loss":"double";
      if (result.outcome!==outcome) throw Error("Replay divergence: " + file);
    }
  }
  w.kf_free(h);
}
console.log("First deaths",causes);
for(const k of Object.keys(causes)){
  const rows=endings.filter(x=>x.key===k);
  console.log(k,"dist",fmt(mean(rows.map(r=>r.d))),"empty",rows.filter(r=>!r.ammo).length,
    "ammo",fmt(mean(rows.map(r=>r.ammo))),fmt(mean(rows.map(r=>r.enemy))));
}
for(const [i,side] of sides.entries()){
  console.log(i?"Opponent":"Infinity",side.length,"shots",side.filter(x=>x.hit).length,"kills");
  let low=0;
  for(const high of [.7,1,1.3,1.6,2,2.5,4,100]){
    const shots=side.filter(x=>x.d>=low&&x.d<high);low=high;
    if(!shots.length)continue;
    const hits=shots.filter(x=>x.hit);
    console.log("<"+high,shots.length,"kills",hits.length,fmt(hits.length/shots.length),"flight",fmt(mean(hits.map(x=>x.t))),
      "self",shots.filter(x=>x.self).length,"coverage",fmt(mean(shots.map(x=>x.p))));
  }
}
