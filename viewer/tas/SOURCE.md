# Killfield TAS (vendored)

This directory is a local copy of the static Hugging Face Space
[`L-Shy-P/Killfield-TAS`](https://huggingface.co/spaces/L-Shy-P/Killfield-TAS)
(MIT), fetched through the user's local proxy on 2026-12-20.

- Space repository revision: `6ec6002cde23ecf9cce26d3e9c9c274029f1363f`
  (2026-12-15, "Sync Killfield TAS viewer: dark themes/palette, custom keymap,
  variable-speed & frame-by-frame Play, auto-recording history, numpad
  isolation, stateful AI priming, and Space README").
- Source: <https://huggingface.co/spaces/L-Shy-P/Killfield-TAS>
- Author's repository: <https://github.com/L-Shy-P/Killfield-TAS>
  (source inspected at `32f34cae6ad096abf12ab4c07d04f012aa7ef6f4`).
- Upstream engine: <https://github.com/Cichlider/killfield> (MIT).
- License: MIT. See `LICENSE` copied from the author's repository and the
  attribution in the Space README/footer.

Local edits made to the copied app:
1. `index.html` — a link `Infinity Lab` back to the existing Infinity G1/G2/G3
   review page (`../index.html`) in the top utility bar.
2. `style.css` — styling for that one link.
3. `src/model-bytes.js` (new) + `src/r21.js`, `src/controllers.js`,
   `src/advisory-worker.js` — transparent loader for the three >100 MB weights.
   A public GitHub fork cannot upload new Git LFS objects and ordinary files
   are capped at 100 MB, so `t10/kfnet.bin`, `t08r2/kfnet.bin`, `t05/kfnet.bin`
   are stored as <=64 MiB `kfnet.bin.partNNN` files plus a `kfnet.bin.chunks.json`
   manifest. `readModelBytes()` reassembles the exact original bytes before any
   model code sees them. Smaller weights keep the original single-file path.

No game/model logic or weights were changed by the chunking layer. Its 21 built-in controllers
include the models missing from the older local viewer: T1.0, T0.8r2, T0.5,
R2.1, V7.1 (9.25B), Neon 1/1.5/2/3/3-aggressive, Prism 2, Anchor, Anchor2,
Fable 5.2, HybridNight, Hybrid (source), and the upgraded Hybrid weights. It
also carries the frame-by-frame TAS editor, match recorder, and the live
WDL win-rate evaluation panel (select a T0.5/T0.8r2/T1.0 eval model and enable
evaluation in Watch mode).

The original Infinity lab remains at `/` (Infinity G1/G2 search, native
planner, guided review, benchmark docs). Open the TAS UI from its header link
or directly at `/tas/index.html`.
