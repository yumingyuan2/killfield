// Size-limit workaround for the large observer weights: GitHub public forks
// cannot upload new Git LFS objects (and ordinary files have a 100 MB cap).
// The three >100 MB weights are committed as <=64 MiB byte-range parts beside
// a small <name>.bin.chunks.json manifest. If no manifest exists this is the
// original streaming fetch, so all small models keep their original path.
//
// Returns Uint8Array (same type as r21.js readResponseBytes).
export async function readModelBytes(url, { signal, onProgress } = {}) {
  const href = typeof url === "string" ? url : url.href;
  let manifest = null;
  let probeError = null;
  // Only these three weights are chunked. Avoid a noisy 404 probe for every
  // other weight (r21 etc. are still ordinary files).
  if (/\/assets\/(?:t10|t08r2|t05)\/kfnet\.bin(?:[?#]|$)/.test(href)) {
    try {
      const r = await fetch(href + ".chunks.json", { signal, cache: "no-store" });
      if (r.ok) manifest = await r.json();
      else if (r.status !== 404) probeError = new Error("chunk manifest: HTTP " + r.status);
    } catch (error) {
      if (error?.name === "AbortError") throw error;
      probeError = error;
    }
  }
  if (manifest) {
    if (!Array.isArray(manifest.parts) || manifest.parts.length < 1 ||
        !Number.isInteger(manifest.size) || manifest.size < 1)
      throw new Error("Invalid chunk manifest for " + href);
    const out = new Uint8Array(manifest.size);
    let offset = 0;
    for (const part of manifest.parts) {
      const r = await fetch(new URL(part, href).href, { signal });
      if (!r.ok) throw new Error(`模型资源加载失败 (${r.status}): ${part}`);
      const bytes = new Uint8Array(await r.arrayBuffer());
      if (offset + bytes.byteLength > out.byteLength)
        throw new Error("Chunk overrun for " + href);
      out.set(bytes, offset);
      offset += bytes.byteLength;
      onProgress?.(offset, manifest.size);
    }
    if (offset !== manifest.size)
      throw new Error(`Chunk size mismatch for ${href}: ${offset} vs ${manifest.size}`);
    onProgress?.(offset, manifest.size);
    return out;
  }
  if (probeError) throw probeError;

  // Original path: one ordinary file.
  const resp = await fetch(href, { signal });
  if (!resp.ok) throw new Error(`模型资源加载失败 (${resp.status}): ${href}`);
  if (!resp.body?.getReader || !onProgress) {
    const bytes = new Uint8Array(await resp.arrayBuffer());
    onProgress?.(bytes.byteLength, bytes.byteLength);
    return bytes;
  }
  const reader = resp.body.getReader();
  const chunks = [];
  let loaded = 0;
  let last = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (!value?.byteLength) continue;
    chunks.push(value);
    loaded += value.byteLength;
    const now = typeof performance !== "undefined" ? performance.now() : Date.now();
    if (now - last > 60) { last = now; onProgress(loaded, 0); }
  }
  const out = new Uint8Array(loaded);
  let offset = 0;
  for (const c of chunks) { out.set(c, offset); offset += c.byteLength; }
  onProgress(loaded, loaded);
  return out;
}
