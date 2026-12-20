// Watch published assets only. A training log, an intermediate epoch or an
// editor's temporary file must not restart a match. Old hosts can serve the
// same small marker without changing the already running HTTP process.
import {createHash} from "node:crypto";
import {watch} from "node:fs";
import {readFile,readdir,writeFile,rename} from "node:fs/promises";
import {fileURLToPath} from "node:url";
import {resolve,join} from "node:path";

const viewer=fileURLToPath(new URL("../viewer/",import.meta.url));
export const marker="infinity-live.json";
const relevant=file=>/^(?:[^/]+\.(?:html|css|js|wasm)|src\/.+\.js|assets\/.+\.(?:json|bin|wasm|js|css|svg|png|webp|woff2))$/i.test(file);

export async function revision(root) {
  const files=[];
  for(const dir of ["","src","assets"]) {
    const entries=await readdir(join(root,dir),{recursive:!!dir,withFileTypes:true});
    for(const file of entries) {
      if(!file.isFile())continue;
      const key=resolve(file.parentPath,file.name).slice(resolve(root).length+1).replaceAll("\\","/");
      if(relevant(key))files.push(key);
    }
  }
  const digest=createHash("sha256");
  let model,manifest,g2,tree,meta2;
  for(const file of files.sort()) {
    const data=await readFile(join(root,file));
    if(file.endsWith(".json")) {
      const meta=JSON.parse(data);
      if(file==="assets/infinity_guide_v1.json")manifest=meta.sha256;
      if(file==="assets/infinity_guide_v2.json")meta2=meta;
    }
    if(file==="assets/infinity_guide_v1.bin")model=createHash("sha256").update(data).digest("hex");
    if(file==="assets/infinity_guide_v2.bin")g2=createHash("sha256").update(data).digest("hex");
    if(file==="assets/infinity_g2_tree.wasm")tree=createHash("sha256").update(data).digest("hex");
    digest.update(file+"\0"+data.length+"\0").update(data);
  }
  if(model!==manifest)throw Error("Waiting for matching G1 weights and manifest");
  if((meta2||g2||tree)&&(!meta2||!g2||!tree||g2!==meta2.sha256||tree!==meta2.physics))
    throw Error("Waiting for consistent G2 weights, simulator and manifest");
  return digest.digest("hex");
}

export function watchViewer(root=viewer, delay=600) {
  let timer, generation=0, closed=false;
  const dest=join(root,marker);
  const schedule=()=>{
    clearTimeout(timer);
    const ticket=++generation;
    timer=setTimeout(async()=>{
      try {
        const build=await revision(root);
        if(closed||ticket!==generation)return;
        let previous;
        try {previous=JSON.parse(await readFile(dest,"utf8"));} catch {}
        if(previous?.build===build)return;
        const tmp=dest+"."+process.pid+"."+ticket+".tmp";
        await writeFile(tmp,JSON.stringify({build,updated:Date.now()})+"\n");
        await rename(tmp,dest);
        console.log("Infinity web build",build.slice(0,12));
      } catch(error) {
        console.warn("Keeping previous web build.",error.message);
      }
    },delay);
  };
  const watcher=watch(root,{recursive:true},(_,name)=>{
    if(!name||relevant(name.replaceAll("\\","/")))schedule();
  });
  watcher.on("error",error=>console.warn("Viewer watcher",error.message));
  schedule();
  return ()=>{ closed=true;clearTimeout(timer);watcher.close(); };
}

// Bridge for a launcher started before --live was available. Exit with that
// specific host, and never restart or stop the user's running server.
if(process.argv[1] && resolve(process.argv[1])===fileURLToPath(import.meta.url)) {
  const pid=Number(process.argv[2]);
  if(!Number.isInteger(pid)||pid<1)throw Error("Expected the live Infinity host PID");
  const close=watchViewer();
  const check=setInterval(()=>{
    try {process.kill(pid,0);} catch(error) {
      if(error.code==="ESRCH"){clearInterval(check);close();}
    }
  },3000);
}
