"""Eight SADR configurations plus the native point baseline, all on PVCNN."""

import torch
from torch import nn

from .measurements import flipblock, reflected
from .pvcnn import PVCNN
from .relations import Relations, mlp, nearest

VARIANTS = (
    "pvcnn",
    "attributes",
    "relations",
    "handcrafted",
    "patch32",
    "idw",
    "near",
    "wide",
    "sadr",
)
NEAR = {"patch32", "idw", "near", "sadr"}
WIDE = {"wide", "sadr"}


def projection(channels):
    return nn.Sequential(
        nn.Conv1d(channels, 64, 1, bias=False),
        nn.BatchNorm1d(64),
        nn.LeakyReLU(0.2),
        nn.Conv1d(64, 64, 1),
    )


class Embedding(nn.Module):
    """Align all branches by point index before the 64-channel sum."""

    def __init__(self, variant, seed):
        super().__init__()
        self.variant = variant
        self.base = mlp(4)
        self.R = None if variant == "attributes" else Relations()
        self.img = self.far = None
        if variant in ("patch32", "handcrafted"):
            self.img = mlp(19)
            if variant == "patch32":
                # Retain the 32 -> 64 layer from the handcrafted comparator.
                torch.random.default_generator.manual_seed(seed)
                self.img[0] = nn.Conv1d(125, 32, 1, bias=False)
        elif variant in NEAR or variant in WIDE:
            # Initialize both projections in a fixed order for the factorial arms.
            torch.random.default_generator.manual_seed(seed)
            local = projection(125)
            if variant in NEAR:
                self.img = local
            if variant in WIDE:
                self.far = projection(147)

    def forward(self, x, neighbors=None, near=None, wide=None, flip=None):
        h = self.base(x)
        if self.R is not None:
            if neighbors is None:
                neighbors = nearest(x[:, :3])
            h = h + self.R(x, neighbors.long())
        if self.img is not None:
            if near is None:
                raise ValueError("Missing block or descriptor input")
            block = near if self.variant == "handcrafted" else flipblock(near, flip)
            h = h + self.img(block)
        if self.far is not None:
            if wide is None:
                raise ValueError("Missing orthogonal planes")
            h = h + self.far(reflected(wide, flip))
        return torch.cat([x, h], dim=1)


class SADR(nn.Module):
    """Point-wise classifier. Input tensors must use the same ordered sites."""

    def __init__(self, variant="sadr", seed=42):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f"Unknown variant {variant}")
        self.variant = variant
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.body = PVCNN(2, extra_feature_channels=1 if variant == "pvcnn" else 65)
            self.embed = None if variant == "pvcnn" else Embedding(variant, seed)

    def encode(self, x, neighbors=None, near=None, wide=None, flip=None):
        """Return B x 68 x N features (B x 4 x N for native PVCNN)."""
        if flip is not None:
            x = x.clone()
            x[:, :3] *= flip
        if self.embed is None:
            return x
        return self.embed(x, neighbors, near, wide, flip)

    def forward(self, x, neighbors=None, near=None, wide=None, flip=None):
        return self.body(self.encode(x, neighbors, near, wide, flip))
