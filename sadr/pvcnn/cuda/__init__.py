"""Optional native CUDA operators, compiled only on explicit request."""

from pathlib import Path

from torch.utils.cpp_extension import load

SRC = Path(__file__).resolve().parent / "src"
_backend = load(
    name="sadr_pvcnn",
    extra_cflags=["-O3", "-std=c++17"],
    sources=[
        str(SRC / name)
        for name in [
            "bindings.cpp",
            "interpolate/trilinear_devox.cpp",
            "interpolate/trilinear_devox.cu",
            "voxelization/vox.cpp",
            "voxelization/vox.cu",
        ]
    ],
)

from .devoxelization import trilinear_devoxelize  # noqa: E402
from .voxelization import avg_voxelize  # noqa: E402

__all__ = ["avg_voxelize", "trilinear_devoxelize"]
