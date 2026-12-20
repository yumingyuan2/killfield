// Cross-platform, offline-capable build. It never overwrites kf_engine.wasm,
// whose hash is part of the ranked replay protocol.
import { spawnSync } from "node:child_process";
import { readFileSync, existsSync, writeFileSync, renameSync, readdirSync, mkdirSync } from "node:fs";
import { createHash } from "node:crypto";
import { resolve, delimiter, join } from "node:path";
import { fileURLToPath } from "node:url";
import { homedir } from "node:os";

const root=fileURLToPath(new URL("..",import.meta.url));
process.chdir(root);
const windows=process.platform==="win32";
const ext=windows?".exe":"";
const toolchains=join(homedir(),".rustup","toolchains");
const local=resolve("engine/target/infinity-std");
const installed=(prefix)=>existsSync(join(prefix,"lib/rustlib/wasm32-unknown-unknown/lib"));
const available=existsSync(toolchains)?readdirSync(toolchains).map((name)=>join(toolchains,name)).filter(
  (dir)=>existsSync(join(dir,"bin","cargo"+ext))):[];
const env={...process.env};
function invoke(command,args) {
  const p=spawnSync(command,args,{stdio:"inherit",env,windowsHide:true});
  if(p.error) throw p.error;
  if(p.status!==0) throw Error(command+" failed with "+p.status);
}
const cached=available.find((dir)=>dir.endsWith("1.95.0-x86_64-pc-windows-msvc"));
if(installed(local)&&cached) {
  env.PATH=join(cached,"bin")+delimiter+process.env.PATH;
  env.CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUSTFLAGS="--sysroot="+local;
} else if (spawnSync("cargo",["-V"],{windowsHide:true}).status!==0){
  const selected=available.find(installed)??available.at(-1);
  if(!selected) throw Error("Install Rust and the wasm32-unknown-unknown target.");
  env.PATH=join(selected,"bin")+delimiter+process.env.PATH;
}
const g2=process.argv.includes("--g2"),g3=process.argv.includes("--g3");
if(g2&&g3)throw Error("Choose one generation to build");
const feature=g3?"infinity_g3":g2?"infinity_g2":"infinity";
const args=["build","--manifest-path","engine/Cargo.toml","--offline","--locked","--release","--features",feature];
if(!process.argv.includes("--native-only")) {
  invoke("cargo",[...args,"--lib","--target","wasm32-unknown-unknown"]);
  const source=resolve(env.CARGO_TARGET_DIR??"engine/target","wasm32-unknown-unknown/release/kf_engine.wasm");
  const bytes=readFileSync(source);
  const wasm=new WebAssembly.Instance(new WebAssembly.Module(bytes)).exports;
  if(!wasm.kf_infinity_view || wasm.inf_record_len()!==250) throw Error("Infinity ABI check failed");
  if(g2&&!wasm.g2_step)throw Error("Missing G2 rollout");
  if(g3&&!wasm.g3_probes)throw Error("Missing G3 tactical features");
  const generation=g3?"g3":"g2";
  if((g2||g3)&&process.argv.includes("--staging"))mkdirSync("outputs/infinity/"+generation,{recursive:true});
  const dest=g2||g3?(process.argv.includes("--staging")?"outputs/infinity/"+generation+"/tree.wasm":"viewer/assets/infinity_"+generation+"_tree.wasm"):"viewer/kf_infinity.wasm";
  const tmp=dest+"."+process.pid+".tmp";
  writeFileSync(tmp,bytes);
  renameSync(tmp,dest);
  console.log(dest,createHash("sha256").update(bytes).digest("hex"));
}
if(process.argv.includes("--native")||process.argv.includes("--native-only")) invoke("cargo",[...args,"--bin","infinity"]);
