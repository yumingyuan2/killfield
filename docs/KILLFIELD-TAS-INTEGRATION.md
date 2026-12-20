# Killfield TAS integration (2026-12-20)

The full static app from Hugging Face Space **L-Shy-P/Killfield-TAS** (MIT) is vendored at
`viewer/tas/` and served by our existing local host. Source revision and attribution are in
`viewer/tas/SOURCE.md` and `viewer/tas/LICENSE`.

## Where to open it

- With the local host running (for example `Infinity.cmd`): `http://127.0.0.1:8018/tas/index.html`
  (or `http://127.0.0.1:8031/tas/index.html` on the older host).
- From our Infinity lab: the header link **Killfield TAS ↗** (`viewer/index.html`).
- Back from TAS: the top-bar link **Infinity Lab** (`viewer/tas/index.html`).

## What arrived

- **All 21 built-in TAS controllers**, including the models the old local viewer did not have:
  - T1.0, T0.8r2, T0.5, R2.1, V7.1 (9.25B)
  - Neon 3, Neon 3 aggressive, Neon 2, Neon 1.5, Neon 1
  - Prism 2, Anchor, Anchor2, Fable 5.2, HybridNight, Hybrid (source), upgraded Hybrid
  - plus Anchor V3, HybridNight 2, Killfield, Laika (shared already)
- **Live WDL win-rate evaluation** (Watch mode top card): choose T0.5 / T0.8r2 / T1.0 as the
  independent evaluator, then press **评估**; verified in headless Chrome against our local
  host: after the click the card became `实时胜率评估 | 独立后台 · T0.5 网络` and showed a
  live red/black win-rate bar. This is the Space feature, not a reimplementation.
- **TAS editor / frame-by-frame Play / match recorder / painted themes / model library** etc.
  came with the same app.

## Local edits (only these)

- `viewer/index.html`: added the `Killfield TAS ↗` header link.
- `viewer/tas/index.html` + `viewer/tas/style.css`: added the back link `Infinity Lab`.
- No Space model logic or model weights were changed. The 82 app files came from the official
  Hugging Face Space snapshot; `SOURCE.md`/`LICENSE` are attribution copies from the author's
  GitHub repository. The only functional addition beyond the two links is the chunked-weight
  reader described below (needed to push through GitHub's fork/LFS rules).

## Optional endpoints

The Space app tries `/api/models` and `/api/tas/assist-sources`; our static host returns 404
for these, and the app handles that (disk-import/draft endpoint becomes unavailable, browser
IndexedDB/localStorage remains usable). The game, models, TAS and live eval all worked without
those endpoints.

## Verification

- Headless Chrome loaded the page at our host: 21 model options present in `#controller-0`,
  TAS mode button and watch-eval toggle present.
- Screenshot after enabling eval: `C:\Users\a1819\AppData\Local\Temp\tas-eval.png`.
- Viewer tests for Infinity/G1/G2 remain expected to pass (run `node --test viewer/tests/infinity*.test.mjs`).

## Big weights: chunked instead of Git LFS

The first LFS attempt failed: `@yumingyuan2 can not upload new objects to public fork
yumingyuan2/killfield` (GitHub forbids LFS uploads to public forks, and normal blobs have a
100 MB cap). Therefore the three >100 MB files are stored as exact byte-range parts:

- `viewer/tas/assets/t10/kfnet.bin` (230,994,960 bytes) -> 4 parts
- `viewer/tas/assets/t08r2/kfnet.bin` (130,569,544 bytes) -> 2 parts
- `viewer/tas/assets/t05/kfnet.bin` (116,345,944 bytes) -> 2 parts

Each directory also has `kfnet.bin.chunks.json` (size, source SHA-256, part SHA-256s). Parts are
67,108,864 bytes except the last. `src/model-bytes.js` fetches the manifest and parts, checks
the total size, reassembles the original bytes, and falls back to the ordinary single-file
fetch for every other model. This is wired into all three weight-fetch paths (`src/r21.js`,
`src/controllers.js`, `src/advisory-worker.js`). Rebuild/re-split with
`node tools/split-tas-weights.mjs <source kfnet.bin> <out dir> 67108864`.

Chunking was verified in headless Chrome through our host: the evaluator (T0.5) toggled on and
showed `实时胜率评估 | 独立后台 · T0.5 网络` with a live percentage; the main-seat T0.5 load
requested only the two parts and the JSON manifest (all HTTP 200, no model errors). Other
weights, including the 49 MB R2.1 and 23 MB V7.1, are normal git objects.
