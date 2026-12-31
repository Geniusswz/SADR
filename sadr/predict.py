"""Apply a trained checkpoint to one crop with fixed indices and no labels."""

import argparse
from pathlib import Path

import numpy as np
import torch

from .inputs import prepare
from .model import SADR


@torch.no_grad()
def infer(checkpoint, crop, output, device="cpu"):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = SADR(saved["variant"])
    model.load_state_dict(saved["state"])
    model.to(device).eval()
    with np.load(crop, allow_pickle=False) as z:
        vox, raw = z["vox"], z["raw"]
        if vox.shape != (saved["sites"],):
            raise ValueError("The site count must match the checkpoint.")
        inputs = prepare(raw, z["spacing"], vox, model.variant, device)
    logits = model(**{k: v[None] for k, v in inputs.items()})
    scores = logits.softmax(1)[0, 1].cpu().numpy()
    decision = scores.astype(np.float64) >= saved["threshold"]
    with output.open("xb") as stream:
        np.savez(
            stream,
            p=scores,
            pulp=decision,
            vox=vox,
            shape=raw.shape,
            threshold=saved["threshold"],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("crop", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    infer(**vars(parser.parse_args()))
