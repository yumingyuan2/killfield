import { Planner, observe, diagnostic, warmPlan } from "./infinity.js";
import { SearchPool, RealTimeSeat, clock } from "./infinity-runtime.js";
import { FORMAT, createOpponent } from "./infinity-match.js";
import { GUIDE_ID } from "./infinity-guide.js";
import { G2_ID } from "./infinity-g2.js";

const el = (id) => document.getElementById("infinity-"+id);
const text = {
  en: {
    web:"Browser", native:"Native", offline:"Offline", preview:"Tactical view", next:"Step",
    setup:"Calibrating…", failed:"Native unavailable · using browser", engine:"Search engine",
    unavailable:"Start the local Infinity server to use native search",
    layers:["Route","Opponent","Bullets","Danger"], frames:"f", nodes:"nodes",
    focus:"Inspect seat", seats:["Left","Right"],
    fallback:"Quick move", fixed:"Fixed", busy:"Waiting for next frame",
  },
  zh: {
    web:"网页实时", native:"本机极限", offline:"离线深度", preview:"战术透视", next:"单帧",
    setup:"正在测量搜索性能…", failed:"本机服务不可用，已切换网页", engine:"搜索引擎",
    unavailable:"启动本机 Infinity 服务后可用",
    layers:["计划路线","对手走位","弹道","危险区"], frames:"帧", nodes:"节点",
    focus:"观察一方", seats:["左方","右方"],
    fallback:"应急动作", fixed:"固定", busy:"等待下一帧",
  },
};

export function registerInfinity(selects, available, value="infinity", label="Infinity") {
  for (const select of selects) {
    const option = new Option(label, value);
    const button = document.createElement("button");
    button.type="button";
    button.dataset.value=value;
    button.setAttribute("role","option");
    button.setAttribute("aria-selected","false");
    button.textContent=option.textContent;
    option.disabled=button.disabled=!available;
    select.appendChild(option);
    select.parentElement.querySelector(".controller-menu").appendChild(button);
  }
}

export function parseExhibition(r) {
  if (!r || r.format!==FORMAT || ![0,1].includes(r.seat) || !Number.isInteger(r.seed) ||
      r.seed<0 || r.seed>0xffffffff || !["laika","killfield","hybrid","anchor_v3","hybrid_night2"].includes(r.opponent) ||
      !Array.isArray(r.actions) || !r.actions.length || r.actions.length>910 ||
      !Array.isArray(r.diagnostics) || r.diagnostics.length!==r.actions.length) {
    throw Error("Invalid Infinity replay");
  }
  const internal=["laika","killfield"].includes(r.opponent);
  if (!r.actions.every((row)=>Array.isArray(row) && row.length===2 &&
      row.every((action,i)=>internal && i!==r.seat ? action===-1 :
        Number.isInteger(action) && action>=0 && action<18))) throw Error("Invalid replay actions");
  if (!r.diagnostics.every((d)=>d && [d.nodes,d.ms,d.depth].every(Number.isFinite) &&
      d.nodes>=0 && d.ms>=0 && Number.isInteger(d.depth) && d.depth>=0 && d.depth<=192 &&
      (d.route==null || (Array.isArray(d.route) && d.route.length<=48 &&
        d.route.length%2===0 && d.route.every(Number.isFinite))))) throw Error("Invalid replay diagnostics");
  return {
    record:{ ...r, name:r.version===G2_ID?"Infinity G2":r.version===GUIDE_ID?"Infinity G1":"Infinity", exhibition:true },
    session:{ frames:r.actions, events:[] },
  };
}
export function openExhibition(w, r) {
  const h=w.kf_new(r.seed,r.opponent==="laika"?1<<(1-r.seat):0);
  createOpponent(w,h,r.opponent,1-r.seat);
  return h;
}
export function playExhibition(w,h,row) {
  for (let i=0;i<2;i++) if (row[i]>=0) w.kf_set_hybrid_action(h,i,row[i]);
  return w.kf_step(h);
}

// setTimeout is only the wakeup. A ticket accepts no result past its original
// 40 ms deadline, even if the UI thread is pre-empted for several frames.
export class PhysicsClock {
  start(plan,commit,strict=false) {
    this.stop();
    const generation=this.generation;
    const begin = (due) => {
      this.due=due;
      plan(due);
      const wake = () => {
        if (this.generation!==generation) return;
        const gap=due-clock();
        if (gap>0) {this.timer=setTimeout(wake,Math.ceil(gap));return;}
        const more=commit(due);
        if (more!==false && this.generation===generation) {
          const now=clock();
          begin(!strict && now>=due+40?now+40:due+40);
        }
      };
      this.timer=setTimeout(wake,Math.max(0,Math.ceil(due-clock())));
    };
    begin(clock()+40);
  }
  alpha(){ return Math.max(0,Math.min(1,1-(this.due-clock())/40)); }
  stop(){
    clearTimeout(this.timer);
    this.generation=(this.generation??0)+1;
  }
}

export class InfinityUI {
  constructor(module, wasm, { restart, step, refresh, adaptive = true }) {
    this.pool=module?new SearchPool(module,wasm):null;
    this.was=wasm;
    this.controllers=[];
    this.generation=0;
    this.seats=[];
    this.timer=new PhysicsClock();
    this.vision=false;
    this.adaptive=adaptive;
    this.lang="en";
    this.engine=el("engine");
    this.focus=el("focus");
    this.layers=["route","enemy","shots","risk"].map(el);
    this.engine.addEventListener("change",restart);
    this.focus.addEventListener("change",()=>{
      this.last=this.controllers.find(c=>c.seat===Number(this.focus.value))?.last;
      refresh();
      this.info(this.last);
    });
    document.addEventListener("keydown",event=>{
      if ((!this.active && !this.exhibition)||event.repeat||
          event.metaKey||event.ctrlKey||event.altKey||event.target?.isContentEditable||
          event.target?.matches?.("input,select,textarea")) return;
      if (event.key.toLowerCase()==="t") el("vision").click();
      if (event.key==="." && !el("step").hidden) step();
    });
    el("vision").addEventListener("click",()=>{
      this.vision=!this.vision;
      el("vision").setAttribute("aria-pressed",String(this.vision));
      el("layers").hidden=!this.vision;
      this.info(this.last);
      if (this.vision) refresh();
      el("vision").blur();
    });
    el("step").addEventListener("click",()=>{ step(); el("step").blur(); });
  }
  translate(lang) {
    this.lang=lang;
    const s=text[lang];
    this.engine.setAttribute("aria-label",s.engine);
    this.engine.options[0].textContent=s.web;
    this.engine.options[1].textContent=s.native;
    this.engine.options[1].title=this.engine.options[1].disabled?s.unavailable:"";
    el("engine-label").textContent=this.exhibition?.mode==="offline"?s.offline:
      this.exhibition?.mode==="native"?s.native:s.web;
    el("vision").querySelector("span").textContent=s.preview;
    el("vision").title=s.preview+" (T)";
    el("step").textContent=s.next;
    el("step").title=s.next+" (.)";
    this.focus.setAttribute("aria-label",s.focus);
    s.seats.forEach((name,i)=>{this.focus.options[i].textContent=name;});
    this.layers.forEach((input,i)=>{input.nextElementSibling.textContent=s.layers[i];});
    this.info(this.last);
  }
  configureNative(available,preferNative) {
    const local=["127.0.0.1","localhost"].includes(location.hostname);
    this.engine.options[1].disabled=!(local && available);
    if (preferNative && available && local) this.engine.value="native";
    this.unavailable=preferNative && this.engine.options[1].disabled;
  }
  clear() {
    this.generation++;
    this.timer.stop();
    this.controllers.forEach(({pilot})=>pilot.close());
    this.controllers=[];
    this.seats=[];
    this.focus.hidden=true;
    this.last=null;
    this.exhibition=null;
    this.reader?.close();
    this.reader=null;
    this.active=false;
    this.ready=false;
    el("controls").hidden=true;
    el("telemetry").textContent="";
  }
  info(data) {
    if (!this.active && !this.exhibition) return;
    const s=text[this.lang];
    const line=el("telemetry");
    line.title="";
    if (this.error) {line.textContent=s.failed;return;}
    if (!data) {line.textContent=this.ready?s.busy:s.setup;return;}
    const n=data.nodes>=1000?(data.nodes/1000).toFixed(1)+"k":data.nodes;
    const fixed = (this.exhibition?.adaptive??this.adaptive) ? "" : s.fixed+" · ";
    const edit=this.exhibition?.intervention;
    line.textContent=fixed+(data.fallback?s.fallback:data.depth+" "+s.frames+" · "+n+" "+s.nodes)
      +" · "+data.ms.toFixed(1)+" ms";
    if(Number.isInteger(edit?.frame)) {
      line.textContent+=(this.lang==="zh"?" · 实验改动 第 ":" · Edited move at ")+edit.frame+
        (this.lang==="zh"?" 帧 ":"f ")+Number(edit.original)+" → "+Number(edit.replacement);
    }
    if (this.vision && Number.isFinite(data.guide?.v) && Number.isFinite(data.guide.risk)) {
      line.title=this.lang==="zh"
        ?"V 为本方预测胜率减去负率。风险为模型估计的本方未来 24 帧内阵亡概率。"
        :"V is predicted win probability minus loss probability. Risk estimates death within 24 frames.";
      line.textContent+=" · V "+data.guide.v.toFixed(2)
        +(this.lang==="zh"?" · 24 帧阵亡风险 ":" · 24f death risk ")+Math.round(data.guide.risk*100)+"%";
      if(Number.isInteger(data.guide.visits)&&Number.isInteger(data.guide.ply)) {
        line.textContent+=" · PUCT "+data.guide.visits+(this.lang==="zh"?" 次 / ":" visits / ")+data.guide.ply+(this.lang==="zh"?" 层":" ply");
      }
    }
  }
  async init() {
    if (!this.pool) throw Error("Infinity module unavailable");
    this.loading??=this.pool.init().catch((e)=>{
      console.warn("Worker pool unavailable. Using local survival search.",e);
      return this.pool;
    });
    await this.loading;
    return this.pool;
  }
  attach(seats, mode, onReady, guides=[]) {
    if (!seats.length) return;
    this.seats=seats;
    this.appliedActions={};
    this.focus.hidden=seats.length<2;
    this.focus.value=String(seats[0]);
    this.active=true;
    this.error=this.unavailable;
    this.mode=mode;
    el("controls").hidden=false;
    el("step").hidden=mode==="play";
    el("step").disabled=true;
    this.engine.hidden=false;
    el("engine-label").hidden=true;
    this.info(null);
    const gen=this.generation;
    this.init().then((pool)=>{
      if (this.generation!==gen) return;
      this.controllers=seats.map((seat)=>({
        seat, pilot:new RealTimeSeat(pool,{seat,dual:seats.length===2,native:this.engine.value==="native",guide:guides[seat]}),
        warm:[],queue:[],failed:0,
      }));
      this.ready=true;
      el("step").disabled=false;
      this.info(null);
      onReady();
    });
  }
  begin(h,due,delay=0) {
    for (const c of this.controllers) {
      if (delay>0) {c.pilot.cancel();continue;}
      const board=observe(this.was,h,c.seat,this.adaptive);
      c.board=board;
      c.pilot.start(board,c.warm,due,this.vision && c.seat===Number(this.focus.value));
    }
  }
  apply(h, delay=0, opening=0) {
    for (const c of this.controllers) {
      if (opening>0) {
        c.queue.length=0;
        this.was.kf_set_hybrid_action(h,c.seat,8);
        this.info(null);
        continue;
      }
      const choice=c.pilot.finish();
      if (choice.error || (c.pilot.native && choice.fallback && ++c.failed>=3)) {
        c.pilot.native=false;
        this.engine.value="web";
        this.error=true;
      }
      if (!choice.fallback) c.failed=0;
      c.warm=warmPlan(choice.record);
      c.queue.push(choice.action);
      const action=c.queue.length>delay?c.queue.shift():8;
      this.was.kf_set_hybrid_action(h,c.seat,action);
      this.appliedActions[c.seat]=action;
      c.last={...diagnostic(choice.record,choice.nodes,choice.ms,choice.fallback),
        trace:choice.trace,board:c.board,guide:choice.guide};
      if (c.seat===Number(this.focus.value)) {
        this.last=c.last;
        this.info(this.last);
      }
    }
  }
  resetRound() {
    for(const c of this.controllers) {
      c.warm=[];c.queue.length=0;c.last=null;c.board=null;c.pilot.cancel();
    }
    this.last=null;
  }
  replay(record) {
    this.clear();
    this.exhibition=record;
    this.error=false;
    this.ready=true;
    this.reader=new Planner(this.was);
    el("controls").hidden=false;
    el("step").hidden=false;
    el("step").disabled=false;
    this.engine.hidden=true;
    el("engine-label").hidden=false;
    this.translate(this.lang);
  }
  show(h,data) {
    if (!data) return;
    this.last={...data, board:observe(this.was,h,this.exhibition.seat,this.exhibition.adaptive)};
    this.info(data);
    if (this.vision) this.refresh(h);
  }
  refresh(h) {
    const seat=this.exhibition?.seat??this.seats.find(i=>i===Number(this.focus.value));
    if (seat===undefined || !h) return;
    const board=this.last?.board??observe(this.was,h,seat,this.exhibition?.adaptive??this.adaptive);
    this.reader??=new Planner(this.was);
    this.reader.load(board);
    this.last={...(this.last??{depth:0,ms:0,nodes:0}),board,trace:this.reader.trace()};
  }
  draw(ctx,x,y) {
    const d=this.last;
    if (!this.vision || !d?.trace || !d.board) return;
    const [route,enemy,shots,risk]=this.layers.map((e)=>e.checked);
    const a=d.trace;
    let i=0;
    const n=a[i++];
    ctx.save();
    ctx.translate(x,y);
    const s=d.board[3];
    ctx.beginPath();
    ctx.rect(0,0,s*d.board[1],s*d.board[2]);ctx.clip();
    ctx.lineCap="round";ctx.lineJoin="round";
    function polyline(points,color,width,alpha=1) {
      if(points.length<4) return;
      ctx.globalAlpha=alpha;
      ctx.strokeStyle=color;
      ctx.lineWidth=width;
      ctx.beginPath();ctx.moveTo(points[0],points[1]);
      for(let j=2;j<points.length;j+=2) ctx.lineTo(points[j],points[j+1]);
      ctx.stroke();
    }
    for(let b=0;b<n;b++){
      i++; // owner
      const len=a[i++];
      const points=a.subarray(i,i+2*len);
      i+=2*len;
      if (risk) polyline(points.subarray(0,26),"#b82e36",s*.37,.105);
      if (shots) {
        polyline(points,"#996221",1,.21);
        polyline(points.subarray(0,72),"#996221",1.8,.87);
        ctx.fillStyle="#996221";ctx.globalAlpha=.78;
        for(let k=2;k<points.length-2;k+=2) {
          if ((points[k]-points[k-2])*(points[k+2]-points[k])<0 ||
              (points[k+1]-points[k-1])*(points[k+3]-points[k+1])<0) {
            ctx.beginPath();ctx.arc(points[k],points[k+1],k<72?2.4:1.3,0,Math.PI*2);ctx.fill();
          }
        }
      }
    }
    const count=a[i++];
    ctx.setLineDash([3,4]);
    for(let k=0;k<count;k++) {
      const weight=a[i++],len=a[i++];
      if (enemy) polyline(a.subarray(i,i+len*2),"#5d5670",1.65,Math.min(.85,.25+weight*3));
      i+=len*2;
    }
    ctx.setLineDash([]);
    if (route && d.route?.length) {
      const points=[d.board[22],d.board[23],...d.route];
      polyline(points,"#fbfaf7",5,.92);
      polyline(points,"#315f62",2.8);
      ctx.beginPath();ctx.arc(points.at(-2),points.at(-1),3.5,0,Math.PI*2);
      ctx.fillStyle="#fbfaf7";ctx.fill();ctx.lineWidth=2;ctx.stroke();
    }
    ctx.restore();
  }
}
