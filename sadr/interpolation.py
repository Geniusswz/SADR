"""SADR-Near-Sampled-only. Only the sampled coordinates and their standardized intensities enter reconstruction."""

import numpy as np
from scipy.spatial import cKDTree


def reconstruct(shape, q, values, chunk=32768):
    """Interpolate all non-sampled sites in the cropped voxel grid. Keep every tie at rank 8."""
    shape = tuple(int(v) for v in shape)
    q = np.ascontiguousarray(q, dtype=np.int64)
    v = np.asarray(values, dtype=np.float32)
    assert (
        len(shape) == 3
        and q.shape == (len(v), 3)
        and v.ndim == 1
        and len(v) >= 8
        and np.isfinite(v).all()
    )
    assert np.unique(np.ravel_multi_index(q.T, shape)).size == len(v)
    tree = cKDTree(q)
    volume = np.full(shape, np.nan, dtype=np.float32)
    volume[tuple(q.T)] = v
    missing = np.flatnonzero(np.isnan(volume))
    for start in range(0, len(missing), chunk):
        flat = missing[start : start + chunk]
        target = np.column_stack(np.unravel_index(flat, shape))
        k = min(12, len(v))
        while len(flat):
            dist, idx = tree.query(target, k=k, p=2, eps=0)
            # Voxel offsets are integer. Squared distances can be compared without floating-point tie breaking.
            d2 = np.rint(dist**2)
            keep = (
                (d2[:, -1] > d2[:, 7]) if k < len(v) else np.ones(len(flat), dtype=bool)
            )
            if keep.any():
                d = d2[keep]
                assert np.all(d[:, 0] > 0)
                w = (d <= d[:, 7, None]) / d
                volume.flat[flat[keep]] = (v[idx[keep]] * w).sum(axis=1) / w.sum(axis=1)
            flat = flat[~keep]
            target = target[~keep]
            k = min(2 * k, len(v))
    assert np.isfinite(volume).all()
    assert np.array_equal(volume[tuple(q.T)], v)
    return volume


def crop(volume, q):
    padded = np.pad(volume, 2, mode="edge")
    patches = np.lib.stride_tricks.sliding_window_view(padded, (5, 5, 5))
    return np.ascontiguousarray(
        patches[tuple(q.T)].reshape(len(q), 125).T, dtype=np.float32
    )
