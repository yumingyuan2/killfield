// G1 learns from the public, pre-input snapshot. The offline encoder and the
// browser use this same function. Distances are in cells, time in frames.
export const GUIDE_ID = "infinity_guide_v1";
export const INPUTS = 203;
const rad = Math.PI/180;
const unit = x => x/(1+Math.abs(x));

// Centre-line wall distance for features only. Collision tests and ricochets
// stay in the physical planner, which also handles wall thickness and corners.
function ray(b,x,y,u,v) {
  const w=b[1], h=b[2], cells=34+10*b[7];
  let i=Math.floor(x), j=Math.floor(y);
  const sx=u>0?1:-1, sy=v>0?1:-1;
  const dx=1/Math.abs(u), dy=1/Math.abs(v);
  let tx=u===0?Infinity:(i+(sx>0)-x)/u;
  let ty=v===0?Infinity:(j+(sy>0)-y)/v;
  for(let n=0;n<=w+h;n++) {
    if(tx<ty) {
      if(i+sx<0 || i+sx>=w || (b[cells+(i+(sx>0))*h+j]&2)) return tx;
      tx+=dx; i+=sx;
    } else {
      if(j+sy<0 || j+sy>=h || (b[cells+i*h+j-(sy<0)]&1)) return ty;
      ty+=dy; j+=sy;
    }
  }
  return 0;
}

export function features(b) {
  const s=b[3], count=b[7];
  const a=[b[1]/12,b[2]/10,Math.min(1,b[4]/750),count/10,unit(b[8]/10),
    b[9]/s/.08,b[10]/s/.08,b[11]/10,...b.subarray(12,22)];
  for(const i of [22,28]) {
    const x=b[i]/s, y=b[i+1]/s, r=b[i+2]*rad;
    a.push(x/b[1], y/b[2], Math.sin(r), -Math.cos(r), b[i+4]/5, b[i+5],
      x-Math.floor(x), y-Math.floor(y));
    for(let j=0;j<10;j++) {
      const angle=j<8?j*Math.PI/4:r+(j-8)*Math.PI;
      a.push(1/(1+ray(b,x,y,Math.sin(angle),-Math.cos(angle))));
    }
  }
  const x=b[22]/s,y=b[23]/s,dx=b[28]/s-x,dy=b[29]/s-y;
  const d=Math.hypot(dx,dy),heading=Math.atan2(dx,-dy);
  const own=heading-b[24]*rad, enemy=heading+Math.PI-b[30]*rad;
  a.push(unit(dx),unit(dy),d/15,1/(1+d),Math.sin(own),Math.cos(own),
    Math.sin(enemy),Math.cos(enemy),Number(ray(b,x,y,Math.sin(heading),-Math.cos(heading))>=d));
  const bullets=[];
  for(let i=34;i<34+10*count;i+=10) {
    const rx=b[i+2]/s-x, ry=b[i+3]/s-y;
    const vx=b[i+4]*7/s, vy=b[i+5]*7/s;
    const row=[b[i+1]?1:-1,b[i+6]/250,b[i+7],b[i+8],unit(rx),unit(ry),
      unit(rx-dx),unit(ry-dy),vx/.09,vy/.09];
    for(const [u,v] of [[rx,ry],[rx-dx,ry-dy]]) {
      const t=-(u*vx+v*vy)/Math.max(1e-9,vx*vx+vy*vy);
      const dt=Math.max(0,Math.min(24,t,b[i+6]));
      row.push(unit(t/12),1/(1+4*Math.hypot(u+vx*dt,v+vy*dt)));
    }
    bullets.push({distance:rx*rx+ry*ry,row});
  }
  for(const bullet of bullets.sort((p,q)=>p.distance-q.distance)) a.push(...bullet.row);
  const out=new Float32Array(INPUTS);
  out.set(a);
  return out;
}

function softmax(z,offset,n) {
  const p=z.slice(offset,offset+n);
  const max=Math.max(...p);
  let sum=0;
  for(let i=0;i<n;i++) sum+=(p[i]=Math.exp(p[i]-max));
  for(let i=0;i<n;i++) p[i]/=sum;
  return p;
}

export class InfinityGuide {
  constructor(meta, weights) {
    if(meta.id!==GUIDE_ID || meta.shape?.join(",")!=="203,256,160,96,42")
      throw Error("Unknown Infinity guide layout");
    let offset=0;
    this.layers=meta.shape.slice(1).map((size,i)=>{
      const input=meta.shape[i];
      const layer={input,size,offset};
      offset+=(input+1)*size;
      return layer;
    });
    if(!(weights instanceof Float32Array) || weights.length!==offset || !weights.every(Number.isFinite))
      throw Error("Invalid Infinity guide weights");
    this.weights=weights;
  }

  static async load() {
    const asset="assets/"+GUIDE_ID;
    const response=await fetch(asset+".json",{cache:"no-cache"});
    if(!response.ok) throw Error("Missing Infinity guide manifest");
    const meta=await response.json();
    const file=await fetch(asset+".bin?v="+meta.sha256);
    if(!file.ok) throw Error("Missing Infinity guide weights");
    const data=await file.arrayBuffer();
    if(globalThis.crypto?.subtle) {
      const hash=new Uint8Array(await crypto.subtle.digest("SHA-256",data));
      if(Array.from(hash,x=>x.toString(16).padStart(2,"0")).join("")!==meta.sha256)
        throw Error("Infinity guide checksum mismatch");
    }
    return new InfinityGuide(meta,new Float32Array(data));
  }

  forward(x) {
    const w=this.weights;
    for(const {size,input,offset} of this.layers) {
      const y=new Float32Array(size);
      let k=offset;
      for(let j=0;j<size;j++) {
        let sum=w[offset+size*input+j];
        for(let i=0;i<input;i++) sum+=w[k++]*x[i];
        y[j]=size===42?sum:Math.max(0,sum);
      }
      x=y;
    }
    return x;
  }

  // All three search backends receive the same prior and value-conditioned
  // coefficients. Never replace geometry, cooldowns, the warm escape route,
  // or a committed move. Skip one-tank settlement (outside training support).
  advise(board,base) {
    if(!board[25] || !board[31]) return {board,params:base};
    const z=this.forward(features(board));
    const policy=softmax(z,0,18), reply=softmax(z,18,18), result=softmax(z,36,4);
    const v=result[0]-result[1];
    const risk=1/(1+Math.exp(-z[40])), pressure=1/(1+Math.exp(-z[41]));
    const view=board.slice();
    let fire=0, enemyFire=0, drive=0;
    for(let i=0;i<9;i++) {
      const p=policy[2*i]+policy[2*i+1];
      drive+=p*(Math.floor(i/3)-1);
      fire+=policy[2*i+1];
      enemyFire+=reply[2*i+1];
      view[12+i]=.75*board[12+i]+.25*(reply[2*i]+reply[2*i+1]);
    }
    if(board[33]) view[21]=.75*board[21]+.25*enemyFire;
    // Reserve shots when ahead, push when a kill is within reach, and give
    // exposure more weight when our predicted 24-frame survival is poor.
    const strike=board[27]?fire:0;
    const scale=[1+.09*strike+.04*pressure,1+.13*risk+.04*v,
      1+.035*v-.08*strike,1+.035*drive+.05*(pressure-risk)-.025*v];
    const params=base.map((x,i)=>Math.max(.1,Math.min(4,x*scale[i])));
    return {board:view,params,guide:{v,risk,pressure,fire:strike,enemyFire,params}};
  }
}
