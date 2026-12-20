"""Search distillation and outcome learning. No live or private opponent input."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
ID = "infinity_guide_v1"
SHAPE = [203, 256, 160, 96, 42]
SEED = 48129


def digest(data):
    return hashlib.sha256(data).hexdigest()


def network():
    layers = []
    for i, (a, b) in enumerate(zip(SHAPE, SHAPE[1:])):
        layers.append(nn.Linear(a, b))
        if i < len(SHAPE) - 2:
            layers.extend((nn.ReLU(), nn.Dropout(0.15)))
    return nn.Sequential(*layers)


def loss(z, rows):
    outcome, move, reply = rows[:, 2:5].long().T
    own = F.cross_entropy(z[:, :18], move, reduction="none")
    # Retain the tactics of losing games, with less imitation near a death.
    weight = 1 + 0.4 * (outcome == 0).float() - 0.5 * rows[:, 5]
    other = F.cross_entropy(z[:, 18:36], reply)
    value = F.cross_entropy(z[:, 36:40], outcome)
    danger = F.binary_cross_entropy_with_logits(z[:, 40:], rows[:, 5:7])
    return (weight * own).mean() + other + 0.6 * value + 2 * danger


@torch.no_grad()
def validate(model, valid, prior):
    model.eval()
    z = torch.cat([model(x[:, 7:]) for x in valid.split(4096)])
    target, move, reply = valid[:, 2:5].long().T
    v = z[:, 36:40].softmax(1)
    label = F.one_hot(target, 4).float()
    return dict(loss=loss(z, valid).item(),
                policy=(z[:, :18].argmax(1) == move).float().mean().item(),
                opponent=(z[:, 18:36].argmax(1) == reply).float().mean().item(),
                outcome_brier=(v - label).square().sum(1).mean().item(),
                constant_brier=(prior - label).square().sum(1).mean().item(),
                risk_brier=(z[:, 40:].sigmoid() - valid[:, 5:7]).square().mean().item())


def train(run, epochs, batch, device):
    torch.manual_seed(SEED)
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    meta = json.loads((run / "samples.json").read_text())
    rows = np.memmap(run / "samples.f32", dtype="<f4", mode="r").reshape(-1, 210)
    if rows.shape != (meta["rows"], meta["stride"]) or meta["inputs"] != SHAPE[0]:
        raise ValueError("Sample manifest mismatch")
    seeds = rows[:, 0].astype(np.int64)
    hold = ((seeds * 2654435761) & 0xffffffff) % 10 == 0
    if not hold.any() or hold.all():
        raise ValueError("Need train and validation seeds")
    train = torch.from_numpy(rows[~hold]).to(device)
    valid = torch.from_numpy(rows[hold]).to(device)
    if not torch.isfinite(train).all() or not torch.isfinite(valid).all():
        raise ValueError("Non-finite features")
    prior = F.one_hot(train[:, 2].long(), 4).float().mean(0)
    print(device, "training", len(train), "validation", len(valid), flush=True)
    model = network().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.00012)
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        for ids in torch.randperm(len(train), device=device).split(batch):
            sample = train.index_select(0, ids)
            opt.zero_grad(set_to_none=True)
            loss(model(sample[:, 7:]), sample).backward()
            opt.step()
        sched.step()
        metrics = validate(model, valid, prior)
        if not np.isfinite(metrics["loss"]):
            raise ValueError("Non-finite loss")
        if not history or metrics["loss"] < min(m["loss"] for m in history):
            best = copy.deepcopy(model.state_dict())
            selected = epoch
        history.append(metrics)
        print(epoch, " ".join(f"{k}={v:.5f}" for k, v in metrics.items()), flush=True)
    model.load_state_dict(best)
    model.cpu().eval()
    # Emit one portable checkpoint. Float32 linear matrices are out x in,
    # immediately followed by their bias. No Python dependency in the viewer.
    payload = b"".join(t.detach().numpy().astype("<f4").tobytes() for t in model.parameters())
    manifest = dict(id=ID, shape=SHAPE, sha256=digest(payload), epoch=selected, epochs=epochs,
                    seed=SEED, batch=batch, trainRows=len(train), validationRows=len(valid),
                    validationSeeds=len(np.unique(seeds[hold])), metrics=history[selected - 1],
                    samples=digest((run / "samples.json").read_bytes()),
                    data={k: v for k, v in meta.items() if k != "files"})
    probe = (torch.arange(SHAPE[0]) % 17 - 8).float() / 8
    manifest["probe"] = model(probe).tolist()
    torch.save(dict(model=model.state_dict(), manifest=manifest), run / (ID + ".pt"))
    refs = valid[:8, 7:].cpu()
    (run / "parity.json").write_text(json.dumps(dict(x=refs.tolist(), y=model(refs).tolist())))
    (run / "history.json").write_text(json.dumps(history, indent=2))
    dst = ROOT / "viewer" / "assets" / ID
    dst.with_suffix(".bin").write_bytes(payload)
    dst.with_suffix(".json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("exported", ID, selected, len(payload), digest(payload))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "outputs/infinity/guide1")
    parser.add_argument("--epochs", type=int, default=32)
    parser.add_argument("--batch", type=int, default=2048)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if min(args.epochs, args.batch) < 1:
        parser.error("Positive epochs and batch required")
    train(args.run, args.epochs, args.batch, args.device)
