"""One G2 run with a bootstrap pause for generating tree self-play."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

BASE = Path(__file__).resolve().parents[1]
RUN = BASE / "outputs/infinity/g2"
MODEL = "infinity_guide_v2"
SHAPE = [239, 160, 112, 80, 64]
RNG = 267011
BATCH = 4096


def mlp():
    layers = []
    for a, b in zip(SHAPE, SHAPE[1:]):
        layers.append(nn.Linear(a, b))
        if b != SHAPE[-1]:
            layers.extend([nn.ReLU(), nn.Dropout(.09)])
    return nn.Sequential(*layers)


def load(names, device):
    rows, metadata, used = [], {}, set()
    for name in names:
        meta = json.loads((RUN / (name + ".json")).read_text())
        if meta["stride"] != 32 + SHAPE[0] or meta["tree"] != checksum((RUN / "tree.wasm").read_bytes()):
            raise ValueError("Rollout or schema changed")
        seeds = set(json.loads((RUN / name / "manifest.json").read_text())["seeds"])
        if used.intersection(seeds):
            raise ValueError("Seed overlap")
        used.update(seeds)
        n = 0
        for part in meta["parts"]:
            a = np.memmap(part, dtype="<f4", mode="c").reshape(-1, meta["stride"])
            rows.append(a)
            n += len(a)
        if n != meta["stats"]["rows"]:
            raise ValueError("Truncated dataset")
        metadata[name] = meta["stats"]
    x = np.concatenate(rows)
    seed = x[:, 0].astype(np.int64)
    if set(np.unique(seed)) != used or not np.isfinite(x).all():
        raise ValueError("Invalid dataset")
    hold = ((seed * 2654435761) & 0xffffffff) % 10 == 0
    summary = dict(stages=metadata, train=int((~hold).sum()), validation=int(hold.sum()),
                   seeds=len(used), validation_seeds=len(np.unique(seed[hold])))
    print(json.dumps(summary), flush=True)
    return torch.from_numpy(x[~hold]).to(device), torch.from_numpy(x[hold]).to(device), summary


def loss(z, x):
    outcome, own, other, best = x[:, 2:6].long().T
    win = (outcome == 0).float()
    v = win - (outcome == 1).float()
    tree = x[:, 13]
    close = (x[:, 6] < 1).float()
    contact = (x[:, 6] < 1.65).float()
    chosen = F.one_hot(own, 18).float()
    teacher = torch.where((best >= 0)[:, None], F.one_hot(best.clamp_min(0), 18).float(), chosen)
    target = torch.where(tree[:, None] > 0, .85*x[:, 14:32] + .15*teacher, teacher)
    # Visits supervise policy. Unsearched exploratory moves get lower weight.
    weight = torch.where(tree > 0, 1.65, torch.where(best >= 0, 1., .22))
    weight *= (1 + .55*win - .35*x[:, 7]) * (1 + .65*close + .3*contact)
    weight *= 1 + .65*target[:, 1::2].sum(1)
    policy = -(target * z[:, :18].log_softmax(1)).sum(1)
    reply = F.cross_entropy(z[:, 18:36], other, reduction="none")
    result = F.cross_entropy(z[:, 36:40], outcome, reduction="none")
    risk = F.binary_cross_entropy_with_logits(z[:, 40:44], x[:, 7:11], reduction="none").mean(1)
    early = F.binary_cross_entropy_with_logits(z[:, 44:46], x[:, 11:13], reduction="none").mean(1)
    # The return of the played action is observed. No fictitious negative
    # labels for the other 17 actions.
    q = z[:, 46:64].gather(1, own[:, None]).squeeze(1).tanh()
    value = (.9*result + 2*risk + .65*early + .4*(q-v).square())
    return (weight*policy + .65*reply + (1 + .55*close)*value).mean()


@torch.no_grad()
def validate(model, x):
    model.eval()
    z = torch.cat([model(a[:, 32:]) for a in x.split(BATCH)])
    p = z[:, 36:40].softmax(1)
    y = F.one_hot(x[:, 2].long(), 4).float()
    close = x[:, 6] < 1
    use = x[:, 5] >= 0
    hit = z[:, 40].sigmoid()
    risk = x[:, 7]
    shot = x[:, 11]
    firing = z[:, 44].sigmoid()
    return dict(loss=loss(z, x).item(),
                policy=(z[use, :18].argmax(1) == x[use, 5]).float().mean().item(),
                outcome_brier=(p-y).square().sum(1).mean().item(),
                close_brier=(p[close]-y[close]).square().sum(1).mean().item(),
                close_risk8_brier=(hit[close]-risk[close]).square().mean().item(),
                close_risk8_constant=risk[close].var(unbiased=False).item(),
                close_fire3_brier=(firing[close]-shot[close]).square().mean().item(),
                close_fire3_constant=shot[close].var(unbiased=False).item())


def checksum(payload):
    return hashlib.sha256(payload).hexdigest()


def phase(finish, device):
    torch.manual_seed(RNG + int(finish))
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    names = ["bootstrap", "diverse"] + (["treeplay"] if finish else [])
    train, valid, data = load(names, device)
    model = mlp().to(device)
    epochs = 20 if finish else 18
    lr = .0012 if finish else .0024
    if finish:
        prev = torch.load(RUN / "intermediate.pt", map_location=device, weights_only=True)
        meta = json.loads((RUN / "treeplay/manifest.json").read_text())
        if not meta["tree"] or meta["teacher"] != prev["manifest"]["sha256"]:
            raise ValueError("Wrong tree teacher")
        model.load_state_dict(prev["model"])
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=.0001)
    history = []
    for epoch in range(1, epochs+1):
        model.train()
        for ids in torch.randperm(len(train), device=device).split(BATCH):
            sample = train.index_select(0, ids)
            opt.zero_grad(set_to_none=True)
            loss(model(sample[:, 32:]), sample).backward()
            opt.step()
        schedule.step()
        m = validate(model, valid)
        if not np.isfinite(m["loss"]):
            raise ValueError("Nonfinite loss")
        if not history or m["loss"] < min(a["loss"] for a in history):
            best = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            selected = epoch
        history.append(m)
        print(epoch, " ".join(f"{k}={v:.5f}" for k, v in m.items()), flush=True)
    model.cpu().eval().load_state_dict(best)
    raw = b"".join(t.detach().numpy().astype("<f4").tobytes() for t in model.parameters())
    name = MODEL if finish else "intermediate"
    probe = (torch.arange(239) % 17 - 8).float()/8
    manifest = dict(id=MODEL, shape=SHAPE, epoch=selected, epochs=epochs, batch=BATCH,
                    stage=name, seed=RNG+int(finish), data=data, sha256=checksum(raw),
                    physics=checksum((RUN / "tree.wasm").read_bytes()),
                    probe=model(probe).tolist(), metrics=history[selected-1])
    if finish:
        manifest["parent"] = prev["manifest"]["sha256"]
        manifest["parentEpoch"] = prev["manifest"]["epoch"]
    torch.save(dict(model=best, manifest=manifest), RUN / (name + ".pt"))
    (RUN / (name + ".bin")).write_bytes(raw)
    (RUN / (name + ".json")).write_text(json.dumps(manifest, indent=2)+"\n")
    (RUN / (name + "-history.json")).write_text(json.dumps(history, indent=2))
    print(name, selected, manifest["sha256"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["bootstrap", "finish"])
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    phase(args.phase == "finish", args.device)
