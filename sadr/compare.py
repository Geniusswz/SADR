"""Paired, case-level intervals for the difference in thin-pulp AP across folds."""

import argparse
from pathlib import Path

import numpy as np

from .metrics import check


def sample_weights(rng, size, draws):
    sampled = rng.multinomial(size, np.full(size, 1.0 / size), size=draws)
    return np.vstack([np.ones(size), sampled])


def case_ap(p, y, t, group_index, weights):
    """Score each resample using exact positive ranks, including ties."""
    p, y, t = check(p, y, t)
    if not t.any() or y.all():
        raise ValueError("Both thin-pulp points and background are required")
    scores = -np.unique(-p[t])
    positive = np.zeros((weights.shape[1], len(scores)))
    negative = np.zeros_like(positive)
    for i in range(len(positive)):
        sel = group_index == i
        background = np.sort(p[sel][~y[sel]])
        ids = np.searchsorted(-scores, -p[sel][t[sel]])
        positive[i] = np.bincount(ids, minlength=len(scores))
        negative[i] = len(background) - np.searchsorted(background, scores)
    out = np.empty(len(weights))
    for start in range(0, len(weights), 80):
        sl = slice(start, start + 80)
        bins = weights[sl] @ positive
        tp = bins.cumsum(axis=1)
        if np.any(tp[:, -1] == 0):
            raise ValueError("A resample has no thin positives")
        total = tp + weights[sl] @ negative
        precision = np.divide(tp, total, out=np.zeros_like(tp), where=total > 0)
        out[sl] = (bins * precision).sum(axis=1) / tp[:, -1]
    return out


def compare(pairs, draws=5000, seed=20261217):
    """Combine matched test folds in the order given, weighting by tooth count."""
    rng = np.random.default_rng(seed)
    seen = set()
    numerator = np.zeros(draws + 1)
    denominator = np.zeros(draws + 1)
    for first, second in pairs:
        with np.load(first, allow_pickle=False) as a, np.load(
            second, allow_pickle=False
        ) as b:
            for key in ("group", "vox", "shape", "y", "t"):
                if not np.array_equal(a[key], b[key]):
                    raise ValueError(f"Unpaired test data: {key}")
            groups, idx = np.unique(a["group"], return_inverse=True)
            idx = idx.ravel()
            if seen.intersection(groups):
                raise ValueError("Test cases must be disjoint across folds")
            seen.update(groups)
            weights = sample_weights(rng, len(groups), draws)
            n = weights @ np.bincount(idx)
            diff = case_ap(a["p"], a["y"], a["t"], idx, weights) - case_ap(
                b["p"], b["y"], b["t"], idx, weights
            )
            numerator += diff * n
            denominator += n
    delta = 100 * numerator / denominator
    return delta[0], *np.percentile(delta[1:], [2.5, 97.5])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pair",
        nargs=2,
        metavar=("FIRST", "SECOND"),
        type=Path,
        action="append",
        required=True,
    )
    args = parser.parse_args()
    delta, low, high = compare(args.pair)
    print(
        f"Thin AP (first minus second): {delta:+.2f} pp, paired 95% CI [{low:+.2f}, {high:+.2f}]"
    )
