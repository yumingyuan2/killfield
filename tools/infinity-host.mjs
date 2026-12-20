// Same-origin desktop host. A single bounded worker pool serves both seats.
// No package manager, model runtime or external network service is required.
import { createServer } from "node:http";
import { spawn } from "node:child_process";
import { readFile } from "node:fs/promises";
import { existsSync } from "node:fs";
import { resolve, extname, sep } from "node:path";
import { fileURLToPath } from "node:url";
import { parseArgs } from "node:util";
import { once } from "node:events";
import { performance } from "node:perf_hooks";
import { encodeRequest, decodeChoice } from "../viewer/src/infinity-runtime.js";
import { VERSION, PARAMS } from "../viewer/src/infinity.js";
import { Match, MATCH_FRAMES, summarise } from "../viewer/src/infinity-match.js";
import { loadGuide, policyFor, saveJSON } from "./infinity-arena.mjs";
import { GUIDE_ID } from "../viewer/src/infinity-guide.js";
import { G2_ID } from "../viewer/src/infinity-g2.js";
import { loadG2 } from "./infinity-g2-train-tree.mjs";
import { watchViewer } from "./infinity-live.mjs";

const root=fileURLToPath(new URL("../viewer",import.meta.url));
const target=process.env.CARGO_TARGET_DIR??fileURLToPath(new URL("../engine/target",import.meta.url));
const binary=resolve(target,"release","infinity"+(process.platform==="win32"?".exe":""));
const responseSize=253*8;
const mime={".html":"text/html; charset=utf-8",".js":"text/javascript",".mjs":"text/javascript",
 ".wasm":"application/wasm",".css":"text/css",".json":"application/json",".webmanifest":"application/manifest+json",
 ".png":"image/png",".svg":"image/svg+xml",".ico":"image/x-icon",".wav":"audio/wav",".mp3":"audio/mpeg",
 ".woff2":"font/woff2",".webp":"image/webp"};

class Native {
  constructor(threads) {
    if (!existsSync(binary)) throw Error("Build the native planner first: node tools/infinity-build.mjs --native");
    this.child=spawn(binary,[String(threads)],{stdio:["pipe","pipe","inherit"],windowsHide:true});
    this.queue=[];
    let carry=Buffer.alloc(0);
    this.child.stdout.on("data",chunk=>{
      carry=Buffer.concat([carry,chunk]);
      while(carry.length>=responseSize) {
        const next=this.queue.shift();
        if (next) next.resolve(carry.subarray(0,responseSize));
        carry=carry.subarray(responseSize);
      }
    });
    const fail=(error)=>{
      this.closed=true;
      for(const pending of this.queue.splice(0)) pending.reject(error);
    };
    this.child.on("exit",()=>fail(Error("Native search process exited")));
    this.child.on("error",fail);
    this.child.stdin.on("error",fail);
  }
  run(input) {
    if(this.closed || this.queue.length>3) return Promise.reject(Error("Planner busy or unavailable"));
    const header=Buffer.alloc(4);
    header.writeUInt32LE(input.byteLength);
    return new Promise((resolve,reject)=>{
      this.queue.push({resolve,reject});
      this.child.stdin.write(Buffer.concat([header,Buffer.from(input.buffer,input.byteOffset,input.byteLength)]));
    });
  }
  close(){ this.child.stdin.end(); }
}

export async function serve({port,threads,web=false,open=false,guide=false,g2=false,live=false}) {
  const host="127.0.0.1:"+port;
  const native=web?null:new Native(threads);
  const server=createServer(async(req,res)=>{
    const send=(status,type,data)=>{
      res.writeHead(status,{"Content-Type":type,"Cache-Control":"no-store","X-Content-Type-Options":"nosniff",
        "X-Infinity-Native":native&&!native.closed?"1":"0"});
      res.end(data);
    };
    const error=(code)=>send(code,"text/plain",String(code));
    if(req.headers.host!==host && req.headers.host!=="localhost:"+port) return error(400);
    if(req.headers.origin && req.headers.origin!=="http://"+req.headers.host) return error(403);
    try {
      const name=decodeURIComponent(new URL(req.url,"http://"+host).pathname);
      if(name==="/api/infinity" && req.method==="GET") {
        return send(200,"application/json",JSON.stringify({version:VERSION,native:!!native&&!native.closed,threads}));
      }
      if(req.method==="POST" && name==="/api/infinity/search" && native){
        if(req.headers["content-type"]!=="application/octet-stream") return error(415);
        const n=Number(req.headers["content-length"]);
        if(!Number.isInteger(n)||n<43*8||n>585*8||n%8!==0) return error(400);
        const blocks=[];
        let got=0;
        for await (const chunk of req) { got+=chunk.length; if(got>n)return error(413); blocks.push(chunk); }
        if(got!==n || res.destroyed) return error(400);
        const bytes=Buffer.concat(blocks);
        // Offline budgets are reserved for the command line.
        const ms=bytes.readDoubleLE(4*8);
        if(!(ms>=1&&ms<=32)) return error(400);
        const answer=await native.run(bytes);
        return send(200,"application/octet-stream",answer);
      }
      if(!["GET","HEAD"].includes(req.method)) return error(405);
      const path=resolve(root,name==="/"?"index.html":"."+name);
      if(!path.startsWith(root+sep)||name.includes("\0")) return error(404);
      send(200,mime[extname(path)]??"application/octet-stream",await readFile(path));
    } catch(e) {error(e.code==="ENOENT"?404:503);}
  });
  let stopWatcher;
  server.on("close",()=>{stopWatcher?.();native?.close();});
  server.listen(port,"127.0.0.1");
  try {await once(server,"listening");} catch(e) {native?.close();throw e;}
  if(live)stopWatcher=watchViewer();
  const url="http://"+host+(g2?"/?left=infinity_g2&right=hybrid_night2":
    guide?"/?left=infinity_guide&right=hybrid_night2":"/?left=infinity&right=anchor_v3");
  console.log("Browser  "+url);
  if (native) console.log("Native   "+url+"&engine=native");
  if (open && process.platform==="win32") {
    const browser=spawn("rundll32.exe",["url.dll,FileProtocolHandler",url+"&lang=zh"],
      {windowsHide:true,stdio:"ignore",detached:true});
    browser.on("error",()=>console.warn("Open the browser URL above."));
    browser.unref();
  }
  return server;
}

async function deep({threads,seat,seed,opponent,maps,width,depth,dir,fixed,guide,g2}) {
  const model=g2?loadG2():guide?loadGuide():null;
  const version=g2?G2_ID:guide?GUIDE_ID:VERSION;
  const {instance:{exports:w}}=await WebAssembly.instantiate(await readFile(resolve(root,"kf_infinity.wasm")));
  const shots=policyFor(opponent);
  const agent=new Native(threads);
  const results=[];
  try {
    for(let i=0;i<maps;i++) {
      for(const s of seat==="both"?[0,1]:[Number(seat)]){
        const match=new Match(w,{seat:s,seed:(seed+i)>>>0,opponent,adaptive:!fixed,mode:"offline",record:true},shots);
        try {
          while(!match.winner) {
            const board=match.board();
            const t=performance.now();
            let choice={action:8,ms:0,nodes:0};
            if(board[25] && (board[31] || board[7])) {
              const a=model?.advise(board,PARAMS,{visits:128,frameLimit:MATCH_FRAMES});
              const pending=agent.run(encodeRequest(a?.board??board,match.warm,a?.params??PARAMS,depth,width,0));
              const action=match.opponentAction();
              const r=await pending;
              const best=decodeChoice(r.buffer.slice(r.byteOffset,r.byteOffset+r.byteLength));
              if (!best) throw Error("Incomplete offline search");
              choice={...best,ms:performance.now()-t,guide:a?.guide};
              match.step(choice,action);
            } else match.step(choice,match.opponentAction());
          }
          const result=match.result();
          saveJSON(resolve(dir,result.seed+"-"+s+".json"),{
            ...match.log,version,params:PARAMS,depth,width,result,
          });
          results.push(result);
          console.log(result.seed,s,result.outcome,result.frames);
        } finally {match.close();}
      }
    }
    const summary=summarise(results);
    saveJSON(resolve(dir,"summary.json"),{mode:"offline",version,opponent,threads,depth,width,summary,results});
    console.log(JSON.stringify(summary));
  } finally {agent.close();}
}

if (process.argv[1] && resolve(process.argv[1])===fileURLToPath(import.meta.url)) {
  const {positionals,values:v}=parseArgs({allowPositionals:true,options:{
    web:{type:"boolean"},fixed:{type:"boolean"},open:{type:"boolean"},
    guide:{type:"boolean"},g2:{type:"boolean"},live:{type:"boolean"},
    port:{type:"string",default:"8018"},threads:{type:"string"},seed:{type:"string",default:"450001"},
    maps:{type:"string",default:"1"},seat:{type:"string",default:"both"},opponent:{type:"string",default:"anchor_v3"},
    width:{type:"string",default:"12"},depth:{type:"string",default:"192"},dir:{type:"string",default:"outputs/infinity/deep"},
  }});
  const mode=positionals[0]??"serve";
  if(v.g2&&v.guide)throw Error("Choose either --guide (G1) or --g2");
  v.threads??=mode==="deep"?"16":"14";
  for(const [key,min,max] of [["port",1,65535],["threads",1,18],["seed",0,4294967295],["maps",1,10000],["width",1,64],["depth",1,192]]) {
    if(!Number.isInteger(+v[key])||+v[key]<min||+v[key]>max) throw Error("Invalid "+key);
    v[key]=+v[key];
  }
  if (!["0","1","both"].includes(v.seat)) throw Error("Invalid seat");
  if(mode==="deep") await deep(v);
  else if(mode==="serve") {
    for (let tries=0;;tries++) {
      try { await serve(v); break; }
      catch(error) {
        if (!v.open || error.code!=="EADDRINUSE" || tries>=10 || v.port>=65535) throw error;
        v.port++;
      }
    }
  }
  else throw Error("Expected serve or deep");
}
