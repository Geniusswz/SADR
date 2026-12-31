"""Read in C order. Channel 62 of the near field is the original center."""

import itertools
from functools import lru_cache

import numpy as np
import torch
from scipy.ndimage import gaussian_filter
from torch.nn import functional as F

planes = ((0, 1), (0, 2), (1, 2))
off = np.zeros((3, 7, 7, 3), dtype=np.int64)
for plane_id, (i, j) in enumerate(planes):
    off[plane_id, :, :, i] = np.arange(-3, 4)[:, None]
    off[plane_id, :, :, j] = np.arange(-3, 4)[None, :]
offset = off.reshape(-1, 3)


@lru_cache(None)
def kernels(dev):
    z = torch.arange(-6, 7, dtype=torch.float32, device=dev)
    v = torch.exp(-0.5 * (z / 1.5).square())
    v = v / v.sum()
    return (v.view(1, 1, 13, 1, 1), v.view(1, 1, 1, 13, 1), v.view(1, 1, 1, 1, 13))


@lru_cache(None)
def shifts(dev):
    return torch.from_numpy(offset.copy()).to(dev)


def prepare_mpr(g, q, device):
    vol = torch.as_tensor(g, dtype=torch.float32, device=device)
    ids = torch.as_tensor(q, dtype=torch.long, device=vol.device)
    sm = vol[None, None]
    for k, pad in zip(
        kernels(vol.device),
        ((0, 0, 0, 0, 6, 6), (0, 0, 6, 6, 0, 0), (6, 6, 0, 0, 0, 0)),
    ):
        sm = F.conv3d(F.pad(sm, pad, mode="replicate"), k)
    return sm[0, 0], ids


def read_mpr(sm, ids, step):
    # Equivalent to per-axis clipping, with only 1 x 147 x N flat gather indices.
    pad = 3 * step
    u = F.pad(sm[None, None], (pad,) * 6, mode="replicate")[0, 0]
    _, y, z = u.shape

    def flat(t):
        return (t[:, 0] * y + t[:, 1]) * z + t[:, 2]

    ctr = flat(ids + pad)
    disp = flat(shifts(u.device) * step)
    return u.reshape(-1)[ctr[None, :] + disp[:, None]].contiguous()


def mpr(g, q, device="cpu", step=3):
    return read_mpr(*prepare_mpr(g, q, device), step)


@lru_cache(None)
def flipindices(dev):
    idx = torch.arange(147, device=dev).view(3, 7, 7)
    tables = []
    for axes in [(), (0,), (1,), (0, 1)]:
        tables.append(
            torch.stack(
                [
                    idx[plane_id].flip([k for k, i in enumerate(pair) if i in axes])
                    for plane_id, pair in enumerate(planes)
                ]
            )
        )
    return torch.stack(tables).reshape(4, -1)


def reflected(v, flip):
    if flip is None:
        return v
    k = (flip[:, 0, 0] < 0).long() + 2 * (flip[:, 1, 0] < 0).long()
    return v.gather(1, flipindices(v.device)[k].unsqueeze(-1).expand_as(v))


maps = {}


def flipblock(ctx, flip):
    if flip is None:
        return ctx
    device = ctx.device
    if device not in maps:
        t = torch.arange(125, device=device).view(5, 5, 5)
        maps[device] = torch.stack([t, t.flip(0), t.flip(1), t.flip((0, 1))]).reshape(
            4, 125
        )
    k = (flip[:, 0, 0] < 0).long() + 2 * (flip[:, 1, 0] < 0).long()
    return torch.gather(ctx, 1, maps[device][k].unsqueeze(2).expand_as(ctx))


OFFSETS = np.delete(
    np.stack(np.unravel_index(np.arange(27), (3, 3, 3)), axis=1) - 1, 13, axis=0
)
QUANTILES = (0, 4, 8, 12, 17, 21, 25)


def descriptors(gray, coords):
    idx = tuple(coords.T)
    center = gray[idx]
    patch_idx = tuple(np.moveaxis(coords[:, None] + OFFSETS[None] + 1, -1, 0))
    patch = np.pad(gray, 1, mode="edge")[patch_idx] - center[:, None]
    channels = [(gaussian_filter(gray, s) - gray)[idx] for s in (0.8, 1.6, 2.8)]
    # Taking only the requested Hessians leaves the voxel filters unchanged.
    for scale in (0.8, 1.6):
        hess = np.empty((len(coords), 3, 3), dtype=np.float32)
        for a, b in itertools.combinations_with_replacement(range(3), 2):
            order = np.bincount([a, b], minlength=3)
            value = (gaussian_filter(gray, scale, order=order) * scale**2)[idx]
            hess[:, a, b] = hess[:, b, a] = value
        eig = np.linalg.eigvalsh(hess)
        u, v, w = np.take_along_axis(eig, np.argsort(np.abs(eig), axis=-1), axis=-1).T
        denom = np.sqrt(np.maximum(v * w, 0)) + 1e-5
        tube = (
            np.maximum(v, 0) * (w > 0) * np.exp(-0.5 * (u / denom).clip(-10, 10) ** 2)
        )
        channels.extend((u, v, w, tube))
    return np.column_stack(
        (center, np.sort(patch, axis=1)[:, QUANTILES], *channels)
    ).astype(np.float32)
