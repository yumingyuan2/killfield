import test from "node:test";
import assert from "node:assert/strict";
import {createHash} from "node:crypto";
import {mkdtemp, mkdir, writeFile, readFile, rm} from "node:fs/promises";
import {join} from "node:path";
import {tmpdir} from "node:os";
import {setTimeout as pause} from "node:timers/promises";
import {marker, revision, watchViewer} from "../../tools/infinity-live.mjs";

test("Live publishing restarts only for changed viewer content, after weights and manifest agree", async t=>{
  const root=await mkdtemp(join(tmpdir(),"infinity-viewer-"));
  const put=(rel,content)=>writeFile(join(root,rel),content);
  const read=async()=>JSON.parse(await readFile(join(root,marker),"utf8")).build;
  async function expectBuild(expected) {
    for(let i=0;i<100;i++) {
      try { if(await read()===expected)return; } catch(e) { if(e.code!=="ENOENT")throw e; }
      await pause(30);
    }
    assert.fail("Expected web build "+expected);
  }
  for(const dir of ["src","assets","tests"])await mkdir(join(root,dir));
  await put("src/infinity-worker.js","initial");
  await put("viewer.js","main");
  await put("kf_infinity.wasm","physics");
  const stop=watchViewer(root,35);
  t.after(async()=>{stop();await rm(root,{force:true,recursive:true});});
  const first=await revision(root);
  await expectBuild(first);
  await put("tests/ignored.js","ignore");
  await put("viewer.js","main");
  await put("assets/net.bin.tmp","ignore");
  assert.equal(await revision(root),first);
  await put("src/infinity-worker.js","new worker");
  const second=await revision(root);
  assert.notEqual(first,second);
  await expectBuild(second);
  const model="new model";
  await put("assets/infinity_guide_v1.bin",model);
  await assert.rejects(revision(root),/matching G1 weights/);
  await pause(100);
  assert.equal(await read(),second);
  const sha256=createHash("sha256").update(model).digest("hex");
  await put("assets/infinity_guide_v1.json",JSON.stringify({sha256}));
  const third=await revision(root);
  assert.notEqual(third,second);
  await expectBuild(third);
  await put("kf_infinity.wasm","new physics");
  const fourth=await revision(root);
  assert.notEqual(fourth,third);
  await expectBuild(fourth);
  await put("assets/infinity_guide_v2.bin",model);
  await assert.rejects(revision(root),/consistent G2/);
  const physics=createHash("sha256").update("rollout").digest("hex");
  await put("assets/infinity_guide_v2.json",JSON.stringify({sha256,physics}));
  await put("assets/infinity_g2_tree.wasm","old rollout");
  await assert.rejects(revision(root),/consistent G2/);
  await pause(100);
  assert.equal(await read(),fourth);
  await put("assets/infinity_g2_tree.wasm","rollout");
  const fifth=await revision(root);
  assert.notEqual(fifth,fourth);
  await expectBuild(fifth);
});
