import {Rollout,G2_INPUTS} from "./infinity-g2-physics.js";
import {bestOf} from "./infinity.js";

export const G2_ID="infinity_guide_v2";
const sigmoid=x=>1/(1+Math.exp(-x));
const clamp=(x,a,b)=>Math.min(b,Math.max(a,x));
const sha256=async bytes=>Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256",bytes)),
  x=>x.toString(16).padStart(2,"0")).join("");

function edges(board,x,z,side,rng) {
  const canShoot=board[27+side*6];
  const shootSoon=sigmoid(z[44+side]);
  const offset=203+18*side;
  const actions=[];
  let sum=0;
  for(let a=0;a<18;a+=canShoot?1:2) {
    const m=a>>1;
    const escape=x[offset+m],aim=x[offset+9+m];
    const q=side?0:Math.tanh(z[46+a]);
    const shot=(a&1)?(.45+1.25*aim+.8*shootSoon):0;
    const logit=.83*z[side*18+a]+shot+2*(escape-1)+.35*q;
    const p=Math.exp(clamp(logit,-14,14));
    sum+=p;
    actions.push({a,p,n:0,w:0,q,escape});
  }
  // Root noise is confined to offline self-play. No sampling in Watch.
  for(const e of actions)e.p=e.p/sum;
  if(rng) {
    const noise=actions.map(()=>-Math.log(Math.max(rng(),1e-9)));
    const total=noise.reduce((s,n)=>s+n,0);
    actions.forEach((e,i)=>{e.p=.86*e.p+.14*noise[i]/total;});
  }
  return actions;
}

// Simultaneous moves: separate PUCT statistics for the two players.
// Neither policy observes the other's choice before committing its own.
function select(actions,node,sign){
  let best,score=-Infinity;
  const scale=1.65*Math.sqrt(1+node.n);
  for(const e of actions) {
    const q=e.n?e.w/e.n:(sign*node.v*.75+e.q*.25-.08);
    const s=q+scale*e.p/(1+e.n);
    if(s>score){best=e;score=s;}
  }
  return best;
}

function distribution(actions,temp=1) {
  const p=new Float32Array(18);
  let sum=0;
  for(const e of actions)sum+=(p[e.a]=e.n**(1/temp));
  for(const e of actions)p[e.a]=sum?p[e.a]/sum:e.p;
  return p;
}

export class InfinityG2 {
  constructor(meta,weights,physics) {
    if(meta.id!==G2_ID||meta.shape?.join(",")!=="239,160,112,80,64")
      throw Error("Unsupported G2 weights");
    this.id=G2_ID;
    let k=0;
    this.layers=meta.shape.slice(1).map((n,i)=>{
      const d=meta.shape[i],start=k;
      k+=(d+1)*n;
      return {n,d,start};
    });
    if(!(weights instanceof Float32Array)||weights.length!==k||!weights.every(Number.isFinite))
      throw Error("Invalid G2 model");
    this.weights=weights;
    this.sim=new Rollout(physics);
  }
  static async load() {
    async function fetchData(file) {
      const r=await fetch("assets/"+file,{cache:"no-store"});
      if(!r.ok)throw Error("G2 load failed "+file);
      return r;
    }
    const meta=await (await fetchData(G2_ID+".json")).json();
    const [nn,wasm]=await Promise.all([G2_ID+".bin?v="+meta.sha256,"infinity_g2_tree.wasm?v="+meta.physics]
      .map(async f=>(await fetchData(f)).arrayBuffer()));
    if(globalThis.crypto?.subtle &&
       (await sha256(nn)!==meta.sha256||await sha256(wasm)!==meta.physics))throw Error("G2 asset mismatch");
    return new InfinityG2(meta,new Float32Array(nn),await WebAssembly.compile(wasm));
  }
  forward(x){
    if(x.length!==G2_INPUTS)throw Error("Invalid G2 input");
    const w=this.weights;
    for(const {n,d,start} of this.layers){
      const y=new Float32Array(n);
      let k=start;
      for(let j=0;j<n;j++){
        let s=w[start+d*n+j];
        for(let i=0;i<d;i++)s+=w[k++]*x[i];
        y[j]=n===64?s:Math.max(0,s);
      }
      x=y;
    }
    return x;
  }
  node(board,loaded=false,rng=null) {
    if(!board[25]||!board[31]) {
      // Impact stops the combat tree. Discount a kill if every held
      // movement for the survivor is already caught in a returning salvo.
      let v=board[25]-board[31];
      if(v&&board[7]) {
        const x=this.sim.input(board,loaded),i=board[25]?203:221;
        v*=.25+.75*Math.max(...x.subarray(i,i+9));
      }
      return {terminal:true,v};
    }
    const x=this.sim.input(board,loaded),z=this.forward(x);
    const max=Math.max(z[36],z[37],z[38],z[39]);
    const win=Math.exp(z[36]-max),loss=Math.exp(z[37]-max);
    const outcome=(win-loss)/(win+loss+Math.exp(z[38]-max)+Math.exp(z[39]-max));
    const risk=sigmoid(z[42]),pressure=sigmoid(z[43]);
    const v=.78*outcome+.14*(pressure-risk)+.08*(sigmoid(z[41])-sigmoid(z[40]));
    return {board,v,n:0,outcome,risk,pressure,soon:sigmoid(z[44]),danger:sigmoid(z[40]),
      own:edges(board,x,z,0,rng),enemy:edges(board,x,z,1,rng),children:new Map()};
  }
  search(board,visits,deadline=Infinity,rng=null,frameLimit=Infinity) {
    const root=this.node(board,false,rng);
    if(root.terminal)throw Error("Search requires two live tanks");
    let depth=0,total=0,expanded=0;
    for(let i=0;i<visits;i++){
      if(performance.now()>=deadline)break;
      let node=root;
      const path=[];
      while(!node.terminal && path.length<7) {
        const us=select(node.own,node,1),them=select(node.enemy,node,-1);
        const key=18*us.a+them.a;
        path.push([node,us,them]);
        let child=node.children.get(key);
        if(!child) {
          const frames=path.length===1?1:path.length<4?2:3;
          const b=this.sim.step(node.board,us.a,them.a,frames);
          child=b[25]&&b[31]&&b[4]>=frameLimit?{terminal:true,v:0}:this.node(b,true);
          node.children.set(key,child);
          expanded++;
          node=child;
          break;
        }
        node=child;
      }
      depth=Math.max(depth,path.length);
      let v=node.v;
      for(let j=path.length-1;j>=0;j--){
        const [parent,us,them]=path[j];
        parent.n++;us.n++;them.n++;
        us.w+=v;them.w-=v;
        v*=.985;
      }
      total+=v;
    }
    return {root,depth,expanded,visits:root.n,value:root.n?total/root.n:root.v,
      policy:distribution(root.own),reply:distribution(root.enemy)};
  }
  advise(board,base,{deadline=Infinity,visits,frameLimit}={}) {
    if(!board[25]||!board[31])return {board,params:base};
    const distance=Math.hypot(board[22]-board[28],board[23]-board[29])/board[3];
    const tree=this.search(board,visits??(distance<1.65?48:distance<3?24:8),deadline,null,frameLimit);
    const {root,policy,reply}=tree;
    const view=board.slice(),bonus=new Float64Array(18);
    const v=.55*root.outcome+.45*tree.value;
    let fire=0,enemyFire=0,drive=0;
    const near=distance<1.65;
    for(const e of root.enemy) {
      const prob=.65*e.p+.35*reply[e.a];
      if(e.a&1)enemyFire+=prob;
      view[12+(e.a>>1)]+=.25*prob;
    }
    for(let m=0;m<9;m++)view[12+m]-=.25*board[12+m];
    if(board[33])view[21]=.75*board[21]+.25*enemyFire;
    for(const e of root.own) {
      const p=.35*e.p+.65*policy[e.a];
      drive+=p*(Math.floor(e.a/6)-1);
      if(e.a&1)fire+=p;
      const q=(e.w+2*e.q)/(e.n+2);
      bonus[e.a]=(near?.80:.28)*(q-tree.value+.65*Math.sqrt(p)+.1*(e.escape-1));
    }
    const strike=board[27]?fire:0;
    const scale=[1+.10*strike+.04*root.pressure,1+.12*root.risk+.045*root.danger+.03*v,
      1+.035*v-.08*strike,1+.035*drive+.05*(root.pressure-root.risk)-.025*v];
    const params=base.map((x,i)=>clamp(x*scale[i],.1,4));
    const guide={v,risk:root.risk,pressure:root.pressure,fire:strike,enemyFire,params,
      visits:tree.visits,ply:tree.depth,expanded:tree.expanded,leafValue:root.outcome,
      treeValue:tree.value,risk8:root.danger,fire3:root.soon};
    return {board:view,params,guide,bonus};
  }
  // Scores may break near ties only among viable physics roots. A dead
  // path, dominated shot or partial depth never replaces the safe result.
  select(records,advice) {
    let best=bestOf(records);
    if(!advice?.bonus||!best||best[8]||best[1]<=-9000)return best;
    const top=best[1];
    for(const r of records) {
      if(!r||r[8]||r[1]<=-9000||r[1]<top-1.25)continue;
      const a=r[1]+advice.bonus[r[0]],b=best[1]+advice.bonus[best[0]];
      if(a>b||(a===b&&r[0]<best[0]))best=r;
    }
    return best;
  }
}
