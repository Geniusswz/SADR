"""Exercise the complete model on a synthetic volume. No patient data or weights."""

import argparse

import numpy as np
import torch

from .inputs import prepare, sample_sites
from .model import SADR, VARIANTS


def phantom():
    x, y, z = np.mgrid[-12:12, -12:12, -20:20]
    radius = (x - 2 * np.sin(z / 8)) ** 2 + y**2
    gray = np.where(radius < 9**2, 0.85, 0.2)
    gray[radius < 1.7**2] = 0.12
    return (gray + np.random.default_rng(42).normal(0, 0.04, gray.shape)).astype(
        np.float32
    )


@torch.no_grad()
def demo(variant, device):
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    raw = phantom()
    vox = sample_sites(raw.size, seedkey=1, tooth=1)
    inputs = prepare(raw, [0.3] * 3, vox, variant, device)
    model = SADR(variant).to(device).eval()
    code = model.encode(**{key: v[None] for key, v in inputs.items()})
    logits = model.body(code)
    assert logits.shape == (1, 2, len(vox)) and torch.isfinite(logits).all()
    print(f"{variant} | synthetic crop {raw.shape} | {len(vox):,} sites")
    print("Inputs:", {k: tuple(v.shape) for k, v in inputs.items()})
    print(f"Representation {tuple(code.shape)} -> logits {tuple(logits.shape)}")
    print(
        f"{sum(p.numel() for p in model.parameters()):,} parameters. Random initialization, no accuracy estimate."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=VARIANTS, default="sadr")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    demo(**vars(parser.parse_args()))
