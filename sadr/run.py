"""Train one split, choose a validation threshold and archive site-level predictions."""

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch

from .inputs import N, prepare, sample_sites, thin_mask
from .metrics import choose_validation, operating, ranking
from .model import SADR, VARIANTS
from .relations import loss


def splits(manifest):
    with manifest.open(encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    parts = {s: [] for s in ("train", "val", "test")}
    groups, files = {}, set()
    for row in rows:
        s, group = row["split"], row["group"]
        if s not in parts or not group or groups.setdefault(group, s) != s:
            raise ValueError("Invalid split or case overlap")
        path = (manifest.parent / row["path"]).resolve()
        if path in files:
            raise ValueError("Repeated crop")
        files.add(path)
        parts[s].append(dict(row, path=path))
    if not all(parts.values()):
        raise ValueError("The manifest must include train, val and test")
    return parts


def load_crop(row, variant, device, n=N):
    with np.load(row["path"], allow_pickle=False) as data:
        raw, spacing = data["raw"], data["spacing"]
        if "vox" in data:
            vox = data["vox"]
        else:
            vox = sample_sites(raw.size, int(row["seedkey"]), int(row["tooth"]), n)
        if vox.shape != (n,):
            raise ValueError(f"Expected {n} fixed sites")
        features = prepare(raw, spacing, vox, variant, device)
        y = data["y"]
        t = data["thin"] if "thin" in data else thin_mask(y)
    if (
        raw.shape != y.shape
        or t.shape != y.shape
        or not np.isin(y, [0, 1]).all()
        or not np.isin(t, [0, 1]).all()
        or np.any(t > y)
    ):
        raise ValueError("Expected nested binary masks on the same crop")
    return (
        features,
        vox,
        y.ravel()[vox].astype(bool),
        t.ravel()[vox].astype(bool),
        raw.shape,
    )


def preload(rows, variant, device, n):
    first = load_crop(rows[0], variant, device, n)
    features = {k: v.new_empty((len(rows), *v.shape)) for k, v in first[0].items()}
    labels = {"group": np.array([r["group"] for r in rows])}
    meta = []
    for i, row in enumerate(rows):
        item = first if i == 0 else load_crop(row, variant, device, n)
        for k, v in item[0].items():
            features[k][i].copy_(v)
        meta.append(item[1:])
    labels.update(
        {k: np.stack(a) for k, a in zip(("vox", "y", "t", "shape"), zip(*meta))}
    )
    return features, labels


def train_slices(n):
    # A singleton cannot update the batch statistics of the global branch.
    if n < 2:
        raise ValueError("At least two training teeth are required")
    edge = n - 5 if n % 4 == 1 else n
    for j in range(0, edge, 4):
        yield slice(j, min(j + 4, edge))
    if edge != n:
        yield slice(edge, edge + 3)
        yield slice(edge + 3, n)


def train(model, rows, device, epochs, n_sites):
    features, meta = preload(rows, model.variant, device, n_sites)
    labels = torch.from_numpy(meta["y"]).to(device)
    n = len(rows)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=0.05)
    for epoch in range(1, epochs + 1):
        lr = 1e-6 + (2e-4 - 1e-6) * 0.5 * (
            1 + np.cos(np.pi * (epoch - 1) / max(epochs - 1, 1))
        )
        for group in opt.param_groups:
            group["lr"] = lr
        order = torch.from_numpy(np.random.default_rng(42 + epoch).permutation(n)).to(
            device
        )
        flips = np.ones((n, 3, 1), np.float32)
        flips[:, :2, 0] = np.random.default_rng(4000 + epoch).choice(
            [-1.0, 1.0], (n, 2)
        )
        flips = torch.from_numpy(flips).to(device)
        model.train()
        torch.manual_seed(42 + epoch)
        total = 0.0
        for sl in train_slices(n):
            ix = order[sl]
            opt.zero_grad(set_to_none=True)
            logits = model(**{k: v[ix] for k, v in features.items()}, flip=flips[sl])
            objective = loss(logits, labels[ix].float())
            objective.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 5.0, error_if_nonfinite=True
            )
            opt.step()
            total += objective.item() * len(ix)
        print(f"Epoch {epoch:02}/{epochs}  mean loss {total / n:.6f}", flush=True)


@torch.no_grad()
def predict(model, rows, device, n_sites, dest):
    model.eval()
    features, meta = preload(rows, model.variant, device, n_sites)
    scores = []
    for i in range(0, len(rows), 4):
        logits = model(**{k: v[i : i + 4] for k, v in features.items()})
        scores.append(logits.softmax(1)[:, 1].cpu().numpy())
    p = np.concatenate(scores)
    np.savez(dest, p=p, **meta)
    return p, meta["y"], meta["t"]


def run(manifest, out, variant, dataset, device, epochs=30, n_sites=N):
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    parts = splits(manifest)
    out.mkdir(exist_ok=False, parents=True)
    model = SADR(variant).to(device)
    train(model, parts["train"], device, epochs, n_sites)
    val = predict(model, parts["val"], device, n_sites, out / "val.npz")
    cut = choose_validation(*val)["dice"]
    torch.save(
        {
            "state": model.state_dict(),
            "variant": variant,
            "threshold": cut,
            "epochs": epochs,
            "sites": n_sites,
        },
        out / "model.pt",
    )
    test = predict(model, parts["test"], device, n_sites, out / "test.npz")
    budgets = (10, 15, 20) if dataset == "pulpy3d" else (5, 10, 15)
    result = {
        "dataset": dataset,
        "variant": variant,
        "sites": n_sites,
        "epochs": epochs,
        "seed": 42,
        "threshold": cut,
        "operating": operating(*test, cut),
        "ranking": ranking(*test, budgets),
    }
    report = json.dumps(result, indent=2, allow_nan=False)
    (out / "metrics.json").write_text(report + "\n", encoding="utf8")
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("out", type=Path, help="A new output directory")
    parser.add_argument("--variant", choices=VARIANTS, default="sadr")
    parser.add_argument("--dataset", choices=["pulpy3d", "tf3s"], required=True)
    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    args = parser.parse_args()
    run(**vars(args))
