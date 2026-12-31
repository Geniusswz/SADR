"""Fixed-site sampling and label-free feature construction on a single crop."""

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt, maximum_filter

from .interpolation import crop, reconstruct
from .measurements import descriptors, mpr
from .model import NEAR, VARIANTS, WIDE
from .relations import nearest

N = 8192


def roi_slices(instance, margin=8):
    """Expand one binary reference instance, clipping at the scan boundary."""
    coords = np.argwhere(instance)
    if instance.ndim != 3 or not len(coords) or margin < 0:
        raise ValueError("Expected a nonempty 3D instance and a non-negative margin")
    lo = np.maximum(coords.min(0) - margin, 0)
    hi = np.minimum(coords.max(0) + margin + 1, instance.shape)
    return tuple(slice(int(i), int(j)) for i, j in zip(lo, hi))


def thin_mask(pulp):
    pulp = np.asarray(pulp, dtype=bool)
    distances = distance_transform_edt(pulp)
    return pulp & (maximum_filter(distances, size=5) <= 1.5)


def sample_sites(size, seedkey, tooth, n=N):
    if size < n:
        raise ValueError("Too few voxels to sample without replacement")
    seed = np.random.SeedSequence([42, seedkey, tooth])
    return np.random.default_rng(seed).choice(size, n, replace=False).astype(np.int32)


def attributes(raw, spacing, vox):
    raw = np.asarray(raw, dtype=np.float32)
    vox = np.asarray(vox)
    h = np.asarray(spacing)
    if raw.ndim != 3 or not np.isfinite(raw).all():
        raise ValueError("Expected a finite 3D CBCT crop")
    if h.shape != (3,) or not np.isfinite(h).all() or (h <= 0).any():
        raise ValueError("Expected 3 positive spacings in array order")
    if (
        vox.ndim != 1
        or vox.dtype.kind not in "iu"
        or len(vox) < 9
        or vox.min() < 0
        or vox.max() >= raw.size
        or len(np.unique(vox)) != len(vox)
    ):
        raise ValueError("Provide distinct, valid C-order flat voxel indices")
    q = np.column_stack(np.unravel_index(vox, raw.shape))
    mid = (np.array(raw.shape) - 1) * h * 0.5
    xyz = (q * h - mid) / np.linalg.norm(mid)
    a = raw.ravel()[vox]
    lo, hi = np.percentile(a, [1, 99])
    a = np.clip(a, lo, hi)
    mu, sd = a.mean(), max(a.std(), 1e-8)
    x = np.vstack([xyz.T, (a - mu) / sd]).astype(np.float32)
    return q, x, (lo, hi, mu, sd)


def prepare(raw, spacing, vox, variant="sadr", device="cpu"):
    """Prepare an unbatched tensor dictionary from a standardized set of sites."""
    if variant not in VARIANTS:
        raise ValueError(variant)
    q, x, stats = attributes(raw, spacing, vox)
    data = {"x": torch.as_tensor(x, device=device)}
    if variant in ("attributes", "pvcnn"):
        return data
    data["neighbors"] = nearest(data["x"][None, :3])[0].int()
    if variant == "relations":
        return data
    if variant == "idw":
        # The reconstruction only receives the shape and sampled measurements.
        gray = reconstruct(raw.shape, q, x[3])
    else:
        lo, hi, mu, sd = stats
        gray = (np.clip(np.asarray(raw, dtype=np.float32), lo, hi) - mu) / sd
    if variant in NEAR:
        data["near"] = torch.as_tensor(crop(gray, q), device=device)
    elif variant == "handcrafted":
        data["near"] = torch.as_tensor(descriptors(gray, q).T.copy(), device=device)
    if variant in WIDE:
        data["wide"] = mpr(gray, q, device=device)
    return data
