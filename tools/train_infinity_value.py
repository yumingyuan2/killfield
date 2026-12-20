"""Supervised value critic for cloned-state search.

Loads the v2e self-play data in outputs/infinity/challenge/value-data (states from
both seats, outcome labels already fixed to absolute seat). Fine-tunes the
critic head of the archived HybridActorCritic, then saves a checkpoint with
metrics. Run with python from D:\\killfield.
"""
import glob, json, os, sys
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, r"C:\kf109\training\night")
from hybrid_model import HybridActorCritic

ROOT = r"D:\killfield\outputs\infinity\challenge\value-data"
OUT = r"D:\killfield\outputs\infinity\challenge\critic-v1"
os.makedirs(OUT, exist_ok=True)
D = 1028

def load_all():
    obs_l, mask_l, y_l, uid_l = [], [], [], []
    for di, dname in enumerate(["anchor", "night2", "hybrid"]):
        root = os.path.join(ROOT, dname)
        for mf in sorted(glob.glob(os.path.join(root, "w*_meta.json"))):
            wid = int(os.path.basename(mf).split("_")[0][1:])
            meta = json.load(open(mf)); n = meta["count"]
            o = np.fromfile(os.path.join(root, f"w{wid}_obs.f32"), np.float32).reshape(n, D)
            m = np.fromfile(os.path.join(root, f"w{wid}_mask.u8"), np.uint8).reshape(n, 10)
            label = "label" if meta.get("labels") == "absolute-live-v1" else "label_fixed"
            y = np.fromfile(os.path.join(root, f"w{wid}_{label}.f32"), np.float32)
            gid = np.fromfile(os.path.join(root, f"w{wid}_gid.u32"), np.uint32)
            obs_l.append(o); mask_l.append(m); y_l.append(y)
            uid_l.append(((di * 100000 + wid) * 100000 + gid.astype(np.int64)).astype(np.int64))
    obs = torch.from_numpy(np.concatenate(obs_l)).float()
    mask = torch.from_numpy(np.concatenate(mask_l)).bool()
    y = torch.from_numpy(np.concatenate(y_l)).float()
    uid = torch.from_numpy(np.concatenate(uid_l).astype(np.int64))
    return obs, mask, y, uid

def report(name, v, y):
    decisive = y.abs() > 0.5
    pred = torch.sign(v[decisive]); true = torch.sign(y[decisive])
    acc = (pred == true).float().mean().item()
    mse = F.mse_loss(v, y).item()
    # AUC-like: P(value of a win > value of a loss) on decisive states
    vw = v[decisive & (y > 0)]; vl = v[decisive & (y < 0)]
    if len(vw) and len(vl):
        # subsample to compute rank statistic
        vw = vw[:4000].cpu().numpy(); vl = vl[:4000].cpu().numpy()
        auc = ((vw[:, None] > vl[None, :]).mean() + 0.5 * (vw[:, None] == vl[None, :]).mean())
    else: auc = float("nan")
    print(f"{name}: n={len(y)} mse={mse:.4f} sign_acc={acc:.3f} auc={auc:.3f} "
          f"mean_win={v[y>0.5].mean().item():.3f} mean_loss={v[y<-0.5].mean().item():.3f}", flush=True)
    return {"n": int(len(y)), "mse": mse, "sign_acc": acc, "auc": float(auc)}

def main():
    torch.manual_seed(1234); np.random.seed(1234)
    dev = torch.device("cuda")
    obs, mask, y, uid = load_all()
    print("total", len(y), "win", int((y > .5).sum()), "loss", int((y < -.5).sum()), "other", int((y.abs() <= .5).sum()), flush=True)
    # split by game uid: uid % 6 == 0 -> validation (can't directly mod torch huge but fine)
    u = uid.numpy(); val = torch.from_numpy((u % 6) == 0).bool()
    tr = ~val
    print("train", int(tr.sum()), "val", int(val.sum()), flush=True)
    payload = torch.load(r"C:\kf109\outputs\challenge\anchor_v3.pt", map_location=dev, weights_only=False)
    model = HybridActorCritic(gated_dodge=True, gated_ammo=True)
    model.load_state_dict(payload["model"], strict=False); model = model.to(dev)
    # stage 1: critic only, frozen representation
    for p in model.parameters(): p.requires_grad_(False)
    for p in model.critic.parameters(): p.requires_grad_(True)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    Xtr = obs[tr].to(dev); Mtr = mask[tr].to(dev); Ytr = y[tr].to(dev)
    Xva = obs[val].to(dev); Mva = mask[val].to(dev); Yva = y[val].to(dev)
    ntr = len(Xtr); bs = 2048
    for ep in range(8):
        model.eval(); model.critic.train()
        perm = torch.randperm(ntr, device=dev)
        tot = 0.0
        for i in range(0, ntr, bs):
            idx = perm[i:i+bs]
            _, v = model(Xtr[idx], Mtr[idx])
            loss = F.smooth_l1_loss(v, Ytr[idx], beta=0.5)
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(idx)
        with torch.no_grad():
            model.eval()
            _, vtr = model(Xtr[:20000], Mtr[:20000]); _, vva = model(Xva, Mva)
        print("stage1 ep", ep, "loss", round(tot / ntr, 4), flush=True)
        report("  train", vtr, Ytr[:20000]); report("  val", vva, Yva)
    # stage 2: unfreeze last layers lightly. trunk + actor gates are not needed
    for name, p in model.named_parameters():
        if name.startswith("critic.") or name.startswith("trunk0.") or name.startswith("map5.") or name.startswith("scalars0.") or name.startswith("bullets"):
            p.requires_grad_(True)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=3e-5)
    best = -1
    for ep in range(5):
        model.eval(); model.train()
        perm = torch.randperm(ntr, device=dev)
        for i in range(0, ntr, bs):
            idx = perm[i:i+bs]
            _, v = model(Xtr[idx], Mtr[idx])
            loss = F.smooth_l1_loss(v, Ytr[idx], beta=0.5)
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            model.eval(); _, vva = model(Xva, Mva)
        metrics = report(f"stage2 ep {ep} val", vva, Yva)
        if metrics["auc"] > best:
            best = metrics["auc"]
            torch.save({"model": model.state_dict(), "meta": {"stage": 2, "epoch": ep, "val": metrics},
                        "critic_weight": model.critic.weight.detach().cpu().numpy(),
                        "critic_bias": model.critic.bias.detach().cpu().numpy()}, os.path.join(OUT, "critic_best.pt"))
    with torch.no_grad():
        model.eval(); _, vva = model(Xva, Mva); met = report("final val", vva, Yva)
    torch.save({"model": model.state_dict(), "meta": {"final": met}}, os.path.join(OUT, "critic_final.pt"))
    # export just critic weights for JS
    w = model.critic.weight.detach().cpu().numpy().reshape(-1).tolist()
    b = model.critic.bias.detach().cpu().numpy().reshape(-1).tolist()
    json.dump({"critic_weight": w, "critic_bias": b, "input": "trunk features 256 (same as HybridPolicy.logits)",
               "val": met}, open(os.path.join(OUT, "critic.json"), "w"))

if __name__ == "__main__":
    main()
