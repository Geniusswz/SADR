"""Evaluate one saved fold (NPZ keys p,y,t). Non-thin pulp is ignored only for thin ranking.
The fixed-FP curve is retrospective and never supplies a deployed threshold.
"""

import numpy as np


def check(p, y, t):
    p = np.asarray(p, dtype=float)
    y = np.asarray(y)
    t = np.asarray(t)
    if (
        p.ndim != 2
        or p.shape != y.shape
        or p.shape != t.shape
        or not np.isfinite(p).all()
        or np.any((p < 0) | (p > 1))
        or not np.all(np.isin(y, [0, 1]))
        or not np.all(np.isin(t, [0, 1]))
        or (t > y).any()
    ):
        raise ValueError("check probabilities and nested binary labels")
    return p, y.astype(bool), t.astype(bool)


def operating(p, y, t, threshold):
    p, y, t = check(p, y, t)
    z = p >= threshold
    v = y.any(1)
    w = t.any(1)

    def mean(x):
        return float(x.mean()) if len(x) else None

    return {
        "N": len(y),
        "Nd": int(v.sum()),
        "Nt": int(w.sum()),
        "Dice": mean(2 * (z & y).sum(1)[v] / (z.sum(1) + y.sum(1))[v]),
        "ThinR": mean((z & t).sum(1)[w] / t.sum(1)[w]),
        "FP": mean((z & ~y).sum(1)),
        "recall": mean((z & y).sum(1)[v] / y.sum(1)[v]),
    }


def choose_validation(p, y, t):
    p, y, t = check(p, y, t)
    if not y.any():
        raise ValueError("no positive validation samples")
    stats = [operating(p, y, t, j / 100) for j in range(1, 100)]
    best = max(range(99), key=lambda j: (stats[j]["Dice"], j))
    valid = [i for i, r in enumerate(stats) if r["recall"] >= 0.9]
    return {
        "dice": (best + 1) / 100,
        "recall90": (max(valid) + 1) / 100 if valid else None,
    }


def ranking(p, y, t, budgets=(10, 15, 20)):
    p, y, t = check(p, y, t)
    neg = p[~y]
    pos = p[t]
    if not len(neg) or not len(pos):
        raise ValueError("both thin positives and background are needed")
    # Exact tie-aware AP and AUROC. Counts use equally weighted points.
    neg.sort()
    pos.sort()
    scores, counts = np.unique(pos, return_counts=True)
    tp = counts[::-1].cumsum()[::-1]
    left = np.searchsorted(neg, scores, side="left")
    right = np.searchsorted(neg, scores, side="right")
    ap = float(np.sum(counts * (tp / (tp + len(neg) - left))) / len(pos))
    roc = float(np.sum(counts * (left + 0.5 * (right - left))) / (len(pos) * len(neg)))
    results = {
        "AP": ap,
        "AUROC": roc,
        "N": len(y),
        "Nthin": int(t.any(1).sum()),
        "n_positive": len(pos),
        "n_background": len(neg),
    }
    # Use one threshold across all teeth per fold. Randomize at the boundary
    # only when a tied background score prevents the requested integer FP total.
    for k in budgets:
        target = int(k * len(y))
        if k < 0 or target != k * len(y) or target > len(neg):
            raise ValueError("infeasible FP target")
        if target == len(neg):
            w = np.ones_like(p)
        else:
            th = neg[-target - 1]
            left, r = (
                np.searchsorted(neg, th, "left"),
                np.searchsorted(neg, th, "right"),
            )
            alpha = (target - (len(neg) - r)) / (r - left)
            w = (p > th).astype(float) + alpha * (p == th)
        assert abs(w[~y].sum() - target) < 1e-6
        valid = t.any(1)
        results["ThinR_at_" + str(k)] = float(
            ((w * t).sum(1)[valid] / t.sum(1)[valid]).mean()
        )
    return results
