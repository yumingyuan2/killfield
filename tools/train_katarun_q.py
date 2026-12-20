"""Train Katarun action-Q network from outputs/infinity/katarun/qdata.

Input x: 1028-float public observation (viewer's own seat).
Output: 18 Q values; supervised on counterfactual returns collected with the
fixed kf_clone path (H8 shallow-v2e continuation + linear critic bootstrap).
"""
import glob, json, os, sys
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

BASE = r"D:\killfield"
DATA = os.path.join(BASE, "outputs/infinity/katarun/qdata")
OUT = os.path.join(BASE, "outputs/infinity/katarun/qmodel-v1")
os.makedirs(OUT, exist_ok=True)
D = 1028

def load():
    xs, qs, gs, dirs = [], [], [], []
    for di, name in enumerate(["night2", "anchor"]):
        root = os.path.join(DATA, name)
        for mf in sorted(glob.glob(os.path.join(root, "w*_meta.json"))):
            wid = int(os.path.basename(mf).split("_")[0][1:])
            meta = json.load(open(mf)); n = meta["rows"]
            x = np.fromfile(os.path.join(root, f"w{wid}_obs.f32"), np.float32).reshape(n, D)
            q = np.fromfile(os.path.join(root, f"w{wid}_q.f32"), np.float32).reshape(n, 18)
            gid = np.fromfile(os.path.join(root, f"w{wid}_gid.u32"), np.uint32)
            xs.append(x); qs.append(q)
            gs.append(((di * 1000 + wid) * 100000 + gid.astype(np.int64)).astype(np.int64))
            print(name, wid, n, flush=True)
    x = torch.from_numpy(np.concatenate(xs)).float()
    q = torch.from_numpy(np.concatenate(qs)).float()
    g = torch.from_numpy(np.concatenate(gs)).long()
    return x, q, g

class QNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(D, 512), nn.ReLU(), nn.Dropout(0.12),
            nn.Linear(512, 256), nn.ReLU(),
            nn.Linear(256, 18),
        )
    def forward(self, x): return self.net(x)

@torch.no_grad()
def evaluate(model, x, q):
    legal = q > -2
    z = model(x)
    zl = z.masked_fill(~legal, -1e9)
    tmask = torch.where(legal, q, torch.full_like(q, -1e9))
    best = tmask.argmax(1)
    pred = zl.argmax(1)
    top1 = (pred == best).float().mean().item()
    # regret in target-Q units, only over states where target Q is not all equal
    tbest = tmask.gather(1, best[:, None]).squeeze(1)
    pval = tmask.gather(1, pred[:, None]).squeeze(1)
    srange = tmask.max(1).values - tmask.masked_fill(~legal, 1e9).min(1).values
    regret = (tbest - pval) / (srange + 1e-6)
    mse = ((z - q).masked_fill(~legal, 0).pow(2).sum(1) / legal.sum(1)).mean().item()
    # correlation over all legal entries
    pv = z[legal].cpu().numpy(); tv = q[legal].cpu().numpy()
    corr = float(np.corrcoef(pv, tv)[0, 1]) if len(pv) > 2 else float("nan")
    return {"top1": top1, "regret": float(regret.mean()), "mse": mse, "corr": corr,
            "n_val": int(len(x))}

def main():
    torch.manual_seed(20261219); np.random.seed(20261219)
    x, q, g = load()
    print("states", len(x), "legal actions", int((q > -2).sum()), flush=True)
    ug = torch.unique(g)
    perm_g = torch.randperm(len(ug), generator=torch.Generator().manual_seed(20261219))
    vg = set(ug[perm_g[:max(1, len(ug) // 5)]].tolist())
    # deterministic 16% of groups go to validation
    val = torch.tensor([int(v) in vg for v in g.tolist()])
    tr = ~val
    print("groups", len(ug), "train states", int(tr.sum()), "val states", int(val.sum()), flush=True)
    dev = torch.device("cuda")
    Xtr, Qtr = x[tr].to(dev), q[tr].to(dev)
    Xva, Qva = x[val].to(dev), q[val].to(dev)
    model = QNet().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    best = -1
    for ep in range(80):
        model.train(); perm = torch.randperm(len(Xtr), device=dev)
        for i in range(0, len(Xtr), 256):
            idx = perm[i:i+256]
            z = model(Xtr[idx]); t = Qtr[idx]; legal = t > -2
            # masked MSE
            mse = ((z - t).pow(2) * legal).sum() / legal.sum().clamp_min(1)
            # soft target from Q-values (temperature 0.12), masked cross entropy
            tl = torch.where(legal, t / 0.12, torch.full_like(t, -1e9))
            tdist = tl.softmax(1)
            zl = z.masked_fill(~legal, -1e9).log_softmax(1)
            ce = -(tdist * zl).sum(1).mean()
            loss = mse + 0.6 * ce
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            trm = evaluate(model, Xtr[:4000], Qtr[:4000])
            vam = evaluate(model, Xva, Qva)
        print(f"ep {ep} train {trm['top1']:.3f} {trm['corr']:.3f} val {vam['top1']:.3f} reg {vam['regret']:.4f} corr {vam['corr']:.3f} mse {vam['mse']:.4f}", flush=True)
        if vam["top1"] + vam["corr"] * 0.2 > best:
            best = vam["top1"] + vam["corr"] * 0.2
            torch.save({"model": model.state_dict(), "metrics": vam}, os.path.join(OUT, "qmodel-best.pt"))
    # export the best weights as plain binary + manifest for JS inference
    payload = torch.load(os.path.join(OUT, "qmodel-best.pt"), map_location="cpu", weights_only=False)
    m = QNet(); m.load_state_dict(payload["model"]); m.eval()
    arr = []
    meta = {"format": "katarun-q-mlp-v1", "input": D, "output": 18, "layers": []}
    for layer in [m.net[0], m.net[3], m.net[5]]:
        w = layer.weight.detach().cpu().numpy().astype("<f4")
        b = layer.bias.detach().cpu().numpy().astype("<f4")
        meta["layers"].append({"in": int(w.shape[1]), "out": int(w.shape[0]), "w": int(sum(len(a) for a in arr)), "b": int(sum(len(a) for a in arr) + len(w))})
        arr.append(w.reshape(-1)); arr.append(b)
    np.concatenate(arr).tofile(os.path.join(OUT, "qmodel.bin"))
    json.dump({**meta, "metrics": payload["metrics"]}, open(os.path.join(OUT, "qmodel.json"), "w"), indent=2)
    print("saved", OUT, payload["metrics"])

if __name__ == "__main__":
    main()
