"""Katarun terminal-label Q training: combines the 200-state probe and the
1,294-state large terminal-rollout set. 20% group validation by game.
"""
import glob, json, os, sys
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0, r"D:\killfield\tools")
from train_katarun_q import QNet

ROOT = r"D:\killfield\outputs\infinity\katarun\qdata-terminal"
OUT = r"D:\killfield\outputs\infinity\katarun\qmodel-v3"
os.makedirs(OUT, exist_ok=True)
dev = torch.device("cuda")

def load():
    xs, qs, gs = [], [], []
    for di, name in enumerate(["night2", "night2-large", "night2-large2", "anchor-large"]):
        root = os.path.join(ROOT, name)
        for mf in sorted(glob.glob(os.path.join(root, "w*_meta.json"))):
            wid = int(os.path.basename(mf).split("_")[0][1:]); n = json.load(open(mf))["rows"]
            xs.append(np.fromfile(os.path.join(root, f"w{wid}_obs.f32"), np.float32).reshape(n, 1028))
            qs.append(np.fromfile(os.path.join(root, f"w{wid}_q.f32"), np.float32).reshape(n, 18))
            gid = np.fromfile(os.path.join(root, f"w{wid}_gid.u32"), np.uint32).astype(np.int64)
            gs.append(((di * 1000 + wid) * 100000 + gid).astype(np.int64))
    return (torch.from_numpy(np.concatenate(xs)).float(),
            torch.from_numpy(np.concatenate(qs)).float(),
            torch.from_numpy(np.concatenate(gs)).long())

def evaluate(model, x, q):
    model.eval()
    with torch.no_grad():
        z = model(x); legal = q > -2
        zl = z.masked_fill(~legal, -1e9)
        tm = torch.where(legal, q, torch.full_like(q, -1e9))
        best = tm.argmax(1); pred = zl.argmax(1)
        top1 = (pred == best).float().mean().item()
        tb = tm.gather(1, best[:, None]).squeeze(1); pv = tm.gather(1, pred[:, None]).squeeze(1)
        rng = (tm.max(1).values - tm.masked_fill(~legal, 1e9).min(1).values).clamp_min(1e-6)
        regret = ((tb - pv) / rng).mean().item()
        corr = float(np.corrcoef(z[legal].cpu().numpy(), q[legal].cpu().numpy())[0, 1])
        mse = ((z - q).pow(2) * legal).sum().item() / legal.sum().item()
    return {"top1": top1, "regret": regret, "corr": corr, "mse": mse, "n_val": int(len(x))}

def main():
    torch.manual_seed(20261220); np.random.seed(20261220)
    x, q, g = load()
    ug = torch.unique(g)
    perm = torch.randperm(len(ug), generator=torch.Generator().manual_seed(7))
    vg = set(ug[perm[:max(1, len(ug) // 5)]].tolist())
    val = torch.tensor([int(v) in vg for v in g.tolist()]); tr = ~val
    print("states", len(x), "labels", int((q > -2).sum()), "groups", len(ug),
          "train", int(tr.sum()), "val", int(val.sum()), flush=True)
    Xtr, Qtr = x[tr].to(dev), q[tr].to(dev)
    Xva, Qva = x[val].to(dev), q[val].to(dev)
    for tag, init in [("scratch", None), ("finetune", r"D:\killfield\outputs\infinity\katarun\qmodel-v1\qmodel-best.pt")]:
        torch.manual_seed(20261220)
        model = QNet().to(dev)
        if init:
            p = torch.load(init, map_location=dev, weights_only=False)
            model.load_state_dict(p["model"])
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4 if init else 3e-4, weight_decay=3e-4)
        best = -1
        for ep in range(120):
            model.train(); p = torch.randperm(len(Xtr), device=dev)
            for i in range(0, len(Xtr), 256):
                idx = p[i:i+256]; z = model(Xtr[idx]); t = Qtr[idx]; legal = t > -2
                mse = ((z - t).pow(2) * legal).sum() / legal.sum().clamp_min(1)
                tl = torch.where(legal, t / 0.08, torch.full_like(t, -1e9))
                td = tl.softmax(1); zl = z.masked_fill(~legal, -1e9).log_softmax(1)
                ce = -(td * zl).sum(1).mean()
                loss = mse + 0.6 * ce
                opt.zero_grad(); loss.backward(); opt.step()
            if ep % 10 == 0 or ep == 119:
                trm = evaluate(model, Xtr, Qtr); vam = evaluate(model, Xva, Qva)
                print(tag, "ep", ep, "train", round(trm["top1"], 3), round(trm["corr"], 3),
                      "val", round(vam["top1"], 3), round(vam["regret"], 3), round(vam["corr"], 3),
                      round(vam["mse"], 3), flush=True)
                if vam["top1"] + vam["corr"] * 0.2 > best:
                    best = vam["top1"] + vam["corr"] * 0.2
                    torch.save({"model": model.state_dict(), "metrics": vam}, os.path.join(OUT, tag + "-best.pt"))
    # choose the better checkpoint by val top1 + .2*corr and export
    cands = []
    for tag in ["scratch", "finetune"]:
        pth = os.path.join(OUT, tag + "-best.pt")
        if os.path.exists(pth):
            p = torch.load(pth, map_location="cpu", weights_only=False)
            cands.append((p["metrics"]["top1"] + 0.2 * p["metrics"]["corr"], tag, p))
    cands.sort(reverse=True, key=lambda t: t[0])
    _, tag, p = cands[0]
    m = QNet(); m.load_state_dict(p["model"]); m.eval()
    arr = []; meta = {"format": "katarun-q-mlp-v2", "input": 1028, "output": 18, "layers": []}; off = 0
    for layer in [m.net[0], m.net[3], m.net[5]]:
        w = layer.weight.detach().cpu().numpy().astype("<f4"); b = layer.bias.detach().cpu().numpy().astype("<f4")
        meta["layers"].append({"in": int(w.shape[1]), "out": int(w.shape[0]), "w": off, "b": off + w.size})
        off += w.size + b.size; arr.append(w.reshape(-1)); arr.append(b)
    np.concatenate(arr).tofile(os.path.join(OUT, "qmodel.bin"))
    json.dump({**meta, "metrics": p["metrics"], "source": tag}, open(os.path.join(OUT, "qmodel.json"), "w"), indent=2)
    print("exported", tag, p["metrics"], flush=True)

if __name__ == "__main__":
    main()
