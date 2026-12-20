// Split a Space weight file into <64 MiB ordinary git blobs because a public
// GitHub fork cannot upload new Git LFS objects. Writes <name>.bin.chunks.json
// plus byte-range parts to --to. The original file is not touched by this tool.
import { readFileSync, writeFileSync, mkdirSync } from "node:fs";
import { createHash } from "node:crypto";
import { basename, resolve, dirname } from "node:path";
const [srcArg, outArg, sizeArg] = process.argv.slice(2);
if (!srcArg || !outArg) throw Error("usage: split-tas-weights.mjs <source file> <out dir> [bytes-per-part]");
const src = resolve(srcArg), out = resolve(outArg), partSize = Number(sizeArg || 64 * 1024 * 1024);
if (!(partSize > 0 && partSize <= 95 * 1024 * 1024)) throw Error("part size must be <=95 MiB");
mkdirSync(out, { recursive: true });
const data = readFileSync(src);
const name = basename(src), parts = [];
for (let i = 0, off = 0; off < data.length; i++, off += partSize) {
  const part = `${name}.part${String(i).padStart(3, "0")}`;
  const slice = data.subarray(off, Math.min(data.length, off + partSize));
  writeFileSync(resolve(out, part), slice);
  parts.push({ name: part, bytes: slice.length, sha256: createHash("sha256").update(slice).digest("hex") });
}
const manifest = {
  format: "killfield-tas-chunked-bin-v1", source: name, size: data.length, partSize,
  sha256: createHash("sha256").update(data).digest("hex"),
  parts: parts.map(p => p.name), partInfo: parts,
};
writeFileSync(resolve(out, `${name}.chunks.json`), JSON.stringify(manifest, null, 2) + "\n");
console.log(name, data.length, "=>", parts.length, "parts", "sha256", manifest.sha256);
