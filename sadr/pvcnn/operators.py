"""Portable PyTorch operators and the study's optional native CUDA path."""

import os

from torch.nn import functional as F


def _native(x):
    return x.is_cuda and os.environ.get("SADR_CUDA_OPS") == "1"


def avg_voxelize(features, indices, resolution):
    if _native(features):
        from .cuda import avg_voxelize as cuda_avg

        return cuda_avg(features, indices, resolution)
    b, c, n = features.shape
    r = resolution
    x, y, z = indices.long().unbind(1)
    index = ((x * r + y) * r + z).unsqueeze(1)
    grid = features.new_zeros(b, c, r**3)
    counts = features.new_zeros(b, 1, r**3)
    counts.scatter_add_(2, index, features.new_ones(b, 1, n))
    grid.scatter_add_(2, index.expand(-1, c, -1), features)
    return (grid / counts.clamp_min_(1)).reshape(b, c, r, r, r)


def trilinear_devoxelize(grid, coords, resolution, training):
    if _native(grid):
        from .cuda import trilinear_devoxelize as cuda_interp

        return cuda_interp(grid, coords, resolution, training)
    # grid_sample takes the last spatial dimension first.
    sample = coords.flip(1).transpose(1, 2) * (2.0 / (resolution - 1)) - 1
    values = F.grid_sample(
        grid, sample[:, None, None], padding_mode="border", align_corners=True
    )
    return values[:, :, 0, 0, :]
