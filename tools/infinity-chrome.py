"""Timed Infinity exhibitions in installed Chrome. Requires Python + playwright.

No server-side simulation. The static server can only serve files in viewer/.
The game, worker scheduler, opponent and official clock all run in the tab.
"""

import argparse
import hashlib
import http.server
import json
import random
import statistics
import threading
import time
from collections import Counter, deque
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlparse

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
VIEWER = ROOT / "viewer"
OFFICIAL = {"anchor_v3": 200, "laika": 50}


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf8")
    # A Windows progress reader can briefly hold the previous summary
    # without FILE_SHARE_DELETE. Keep running games alive while it closes.
    for attempt in range(21):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            if attempt == 20:
                raise
            time.sleep(0.05)


class StaticHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(VIEWER), **kwargs)

    def log_message(self, *args):
        pass


@contextmanager
def server(url):
    if url:
        yield url.rstrip("/")
        return
    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), StaticHandler) as httpd:
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        try:
            yield f"http://127.0.0.1:{httpd.server_port}"
        finally:
            httpd.shutdown()


def hashes(opponent, guide, g2=False):
    files = [VIEWER / x for x in ("kf_infinity.wasm", "kf_engine.wasm", "viewer.js", "index.html", "style.css")]
    files += sorted((VIEWER / "src").glob("*.js"))
    if g2:
        files += [VIEWER / "assets" / ("infinity_guide_v2" + ext) for ext in (".json", ".bin")]
        files.append(VIEWER / "assets" / "infinity_g2_tree.wasm")
    elif guide:
        files += [VIEWER / "assets" / ("infinity_guide_v1" + ext) for ext in (".json", ".bin")]
    if opponent not in ("laika", "killfield"):
        files += [VIEWER / "assets" / (opponent + ext) for ext in (".json", ".bin")]
    return {f.relative_to(VIEWER).as_posix(): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}


def aggregate(results):
    c = Counter(r["outcome"] for r in results)
    out = {outcome: c[outcome] for outcome in ("win", "loss", "double", "timeout")}
    out.update(total=len(results), winRate=c["win"] / len(results))
    for key in ("frames", "fallback", "decisions", "searches", "reduced", "emergency",
                "stalls", "lateOpponent", "elapsed"):
        out[key] = sum(r[key] for r in results)
    out["hz"] = 1000 * out["frames"] / out["elapsed"]
    out["maxLag"] = max(r["maxLag"] for r in results)
    out["seats"] = [dict(Counter(r["outcome"] for r in results if r["seat"] == i)) for i in (0, 1)]
    out["depths"] = dict(sum((Counter(r["depths"]) for r in results), Counter()))
    return out


def in_tabs(pages, jobs, folder, resume):
    """One independent real-time clock per tab. Only schedule between games."""
    ready = deque()
    running = {}
    todo = deque()
    for opts in jobs:
        dest = folder / f"{opts['seed']}-{opts['seat']}.json"
        if resume and dest.exists():
            yield opts, dest, json.loads(dest.read_text(encoding="utf8"))
        else:
            todo.append((opts, dest))

    def start(i):
        if not todo:
            return
        opts, dest = running[i] = todo.popleft()
        pages[i].evaluate("""o => {
            window.exhibitionResult = __kf.runExhibition(o).then(JSON.stringify);
            window.exhibitionResult.then(() => gameFinished(), () => gameFinished());
        }""", opts)

    for i, page in enumerate(pages):
        page.expose_function("gameFinished", lambda i=i: ready.append(i))
        start(i)
    while running:
        if not ready:
            pages[0].wait_for_timeout(50)
            continue
        i = ready.popleft()
        opts, dest = running.pop(i)
        log = json.loads(pages[i].evaluate("() => window.exhibitionResult"))
        save(dest, log)
        start(i)
        yield opts, dest, log


def play(args):
    folder = args.dir.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    count = args.maps
    if args.formal:
        # Paired starts, fresh maps, no rerolling hard spawns or timing misses.
        seeds = random.Random(args.seed).sample(range(1_000_000, 2**32), count)
    else:
        seeds = [(args.seed + i) % 2**32 for i in range(count)]
    games = [(seed, seat) for seed in seeds for seat in (0, 1)]
    spec = dict(mode=args.mode, opponent=args.opponent, formal=args.formal, adaptive=not args.fixed,
                seed=args.seed, seeds=seeds, files=hashes(args.opponent, args.guide, args.g2),
                guide=args.guide or args.g2, g2=args.g2,
                hz=25, frameMs=40, frameLimit=750, games=len(games), delay=0, tabs=args.tabs)
    results, latencies = [], []
    with server(args.url) as origin, sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", headless=True, args=[
            "--disable-background-timer-throttling", "--disable-renderer-backgrounding",
            "--disable-backgrounding-occluded-windows",
        ])
        errors, native_requests = [], []
        controller = "infinity_g2" if args.g2 else "infinity_guide" if args.guide else "infinity"
        url = origin + "/?arena=1&left=" + controller + "&right=" + args.opponent
        if args.opponent == "laika" and not spec["guide"]:
            url += "&pure=1"
        pages = []
        for _ in range(args.tabs):
            page = browser.new_page(viewport={"width": 1280, "height": 960})
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.on("request", lambda request: native_requests.append(request.url)
                    if "/api/infinity" in request.url else None)
            page.route("https://**/*", lambda route: route.abort())
            page.goto(url, wait_until="domcontentloaded")
            page.wait_for_function("typeof window.__kf?.runExhibition === 'function'", timeout=90000)
            pages.append(page)
        spec["chrome"] = browser.version
        spec["hardwareConcurrency"] = page.evaluate("navigator.hardwareConcurrency")
        manifest = folder / "manifest.json"
        if manifest.exists():
            if not args.resume or json.loads(manifest.read_text(encoding="utf8")) != spec:
                raise RuntimeError("Use a fresh results directory, or --resume with the same frozen build and seeds.")
        else:
            if list(folder.glob("*.json")):
                raise RuntimeError("Nonempty results directory")
            save(manifest, spec)
        workers = [p.evaluate("__kf.infinity.pool.workers.length") for p in pages]
        print("Chrome", browser.version, url, "workers per tab", workers, flush=True)
        jobs = [dict(seed=s, seat=i, opponent=args.opponent, mode=args.mode,
                     adaptive=not args.fixed, guide=spec["guide"], g2=args.g2) for s, i in games]
        order = {game: i for i, game in enumerate(games)}
        for index, (opts, dest, log) in enumerate(in_tabs(pages, jobs, folder, args.resume), 1):
            seed, seat = opts["seed"], opts["seat"]
            r = log["result"]
            if (any(log.get(k, False if k == "g2" else None) != v for k, v in opts.items()) or
                    r["seed"] != seed or r["seat"] != seat or
                    (args.guide and (log["version"] != "infinity_guide_v1" or
                                     not any(d.get("guide") for d in log["diagnostics"]))) or
                    (args.g2 and (log["version"] != "infinity_guide_v2" or
                                  not any(d.get("guide", {}).get("visits", 0) > 0 for d in log["diagnostics"]))) or
                    r["outcome"] not in ("win", "loss", "double", "timeout") or
                    r["frames"] != len(log["actions"]) or r["frames"] != len(log["diagnostics"]) or
                    log["frameMs"] != 40 or not log["workers"]):
                raise ValueError("Invalid recorded game " + str(dest))
            if errors or (args.mode == "web" and native_requests):
                raise RuntimeError((errors, native_requests))
            results.append(r)
            results.sort(key=lambda row: order[row["seed"], row["seat"]])
            latencies.extend(d["ms"] for d in log["diagnostics"] if d["ms"] > 0)
            a = aggregate(results)
            if len(latencies) >= 2:
                quantiles = statistics.quantiles(latencies, n=100, method="inclusive")
                a["searchMs"] = {key: quantiles[k - 1] for k, key in ((50, "p50"), (95, "p95"), (99, "p99"))}
            complete = index == len(games)
            save(folder / "summary.json", dict(
                spec=spec, complete=complete, version=log["version"], params=log["params"],
                width=log["width"], stages=log["stages"], workers=workers[0] if len(workers)==1 else workers,
                summary=a, results=results, nativeRequests=len(native_requests)))
            print(f"{index:3}/{len(games)} {seed}-{seat} {r['outcome']:7} {r['frames']:3}f "
                  f"{a['win']}/{a['loss']}/{a['double']}/{a['timeout']} {a['winRate']:.2%} "
                  f"{a['hz']:.3f} Hz fallback {a['fallback']}/{a['decisions']}", flush=True)
        browser.close()
    print(json.dumps(a, ensure_ascii=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dir", type=Path, required=True)
    cli.add_argument("--opponent", default="anchor_v3",
                     choices=("laika", "anchor_v3", "hybrid", "hybrid_night2", "killfield"))
    cli.add_argument("--seed", type=int, default=436200)
    cli.add_argument("--maps", type=int)
    cli.add_argument("--formal", action="store_true")
    generation = cli.add_mutually_exclusive_group()
    generation.add_argument("--guide", action="store_true", help="Use Infinity G1")
    generation.add_argument("--g2", action="store_true", help="Use Infinity G2 with simultaneous PUCT")
    cli.add_argument("--tabs", type=int, default=1, help="Independent 25 Hz Chrome pages")
    cli.add_argument("--fixed", action="store_true", help="Without in-round frequency adaptation")
    cli.add_argument("--resume", action="store_true", help="Use completed logs from the identical batch")
    cli.add_argument("--mode", choices=("web", "native"), default="web")
    cli.add_argument("--url", help="Use an existing loopback viewer host, only for non-formal testing")
    args = cli.parse_args()
    if args.formal:
        if args.mode != "web" or args.opponent not in OFFICIAL or args.url or args.fixed or args.maps is not None:
            cli.error("--formal uses the pure web viewer and fixed paired sample size for Anchor V3 or Laika")
        args.maps = OFFICIAL[args.opponent]
    if args.maps is None:
        args.maps = 3
    if not 1 <= args.maps <= 10000:
        cli.error("Expected 1..10000 maps")
    if not 1 <= args.tabs <= min(args.maps*2, 12) or (args.mode == "native" and args.tabs != 1):
        cli.error("Expected 1..12 tabs, at most one per game. Native uses one tab.")
    if args.mode == "native" and not args.url:
        cli.error("Native testing requires --url of the local Infinity host")
    if args.url and (urlparse(args.url).hostname not in ("localhost", "127.0.0.1") or
                     urlparse(args.url).scheme != "http"):
        cli.error("Expected a loopback URL")
    play(args)
