# Reproducing the point experiments

[Project home](../README.md) · [Input code](../sadr/inputs.py) · [Training](../sadr/run.py) · [Aggregate results](../results/scores.csv)

## 1. Prepare single-tooth crops

Obtain the CBCT volumes and annotations through [Pulpy3D](https://ditto.ing.unimore.it/pulpy3d/) and the [ToothFairy3 challenge](https://ditto.ing.unimore.it/toothfairy3/) under their respective access terms. The code starts from aligned, single-tooth crops. The datasets, original case assignments, subject identifiers, point predictions and trained weights are excluded.

- **Pulpy3D.** The study used reference pulp instances for localization (oracle ROI). Each eligible semantic pulp component was assigned to its largest-overlap pulp instance at a minimum overlap of 50% of the component. Components assigned to the same instance were merged. The instance used for localization and the merged label used for evaluation can differ. After the study's screening and duplicate removal, there were 148 cases and 1,745 teeth.
- **ToothFairy3 S.** Use the reference **tooth** instance for localization and its corresponding pulp annotation for labels. The study used scans with an S prefix from Set C, retaining 50 cases and 1,062 eligible teeth.
- Expand the tight axis-aligned box by eight voxels per side and clip to scan bounds. Draw 8,192 sites uniformly without replacement inside this region. Given the box, the draw does not use the pulp labels. Keep each site's original crop index and reuse the exact ordered array for every model.

All reported metrics are conditional on this localization and sampling protocol. The study evaluates classification at sampled points, without automatic tooth localization or completion of a dense mask.

### Local file contract

One `.npz` file per tooth. Store only numeric arrays and keep the entire data directory local.

| Key | Shape | Meaning |
|---|---|---|
| `raw` | X × Y × Z | CBCT crop before standardization |
| `spacing` | 3 | Positive voxel spacings in mm, in the same order as the array axes |
| `y` | X × Y × Z | Binary reference pulp mask |
| `thin` | X × Y × Z | Binary thin-pulp mask contained in `y`. Supply the study mask when available |
| `vox` | 8192 | Distinct flat C-order voxel indices. Supply the original vector to replay a draw |

If `thin` is omitted, the loader computes the Euclidean distance to the nearest background voxel and retains pulp voxels whose maximum distance in a 5 × 5 × 5 window is at most 1.5 **voxels**. Computing this after cropping can change labels at the crop boundary. If `vox` is omitted, the loader uses NumPy's `SeedSequence([42, seedkey, tooth])`. Different IDs generally produce different sites.

Example with arrays already loaded into Python, one reference instance per call:

```python
from pathlib import Path
import numpy as np
from sadr.inputs import roi_slices, sample_sites, thin_mask


def save_tooth(path, scan, instance, pulp, spacing, seedkey, tooth):
    box = roi_slices(instance, margin=8)
    raw = scan[box].astype("float32")
    vox = sample_sites(raw.size, seedkey, tooth)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        raw=raw,
        spacing=np.asarray(spacing),
        y=pulp[box],
        thin=thin_mask(pulp)[box],
        vox=vox,
    )
```

Use a CSV per split. Paths are relative to the manifest, `group` is a local case key and `seedkey` and `tooth` are nonnegative integers. These names are examples. The train, validation and test groups must be disjoint.

```csv
path,group,split,seedkey,tooth
crops/a.npz,g01,train,1,1
crops/b.npz,g01,train,1,2
crops/c.npz,g02,val,2,1
crops/d.npz,g03,test,3,1
```

Each validation and test set should include pulp, thin pulp and enough background for the requested false-positive budgets. Preserve row order across paired runs.

<details>
<summary>Study splits · cases / teeth</summary>

| Split | Training | Validation | Test |
|---|---:|---:|---:|
| Pulpy3D 0 | 111 / 1,289 | 7 / 109 | 30 / 347 |
| Pulpy3D 1 | 110 / 1,262 | 8 / 123 | 30 / 360 |
| Pulpy3D 2 | 111 / 1,283 | 8 / 123 | 29 / 339 |
| Pulpy3D 3 | 111 / 1,280 | 7 / 106 | 30 / 359 |
| Pulpy3D 4 | 111 / 1,278 | 8 / 127 | 29 / 340 |
| ToothFairy3 S | 35 / 767 | 5 / 96 | 10 / 199 |

</details>

## 2. Run a split

From the repository root, install [requirements](../requirements.txt) in an isolated environment. Use a CUDA-enabled PyTorch build for training on an NVIDIA GPU. Each command creates a **new** directory.

```bash
python -m sadr.run data/P0.csv runs/P0/sadr --dataset pulpy3d --variant sadr
python -m sadr.run data/P0.csv runs/P0/near --dataset pulpy3d --variant near
python -m sadr.run data/P0.csv runs/P0/idw  --dataset pulpy3d --variant idw
python -m sadr.run data/T0.csv runs/T0/sadr --dataset tf3s --variant sadr
```

Repeat for P1–P4 using the corresponding manifests. The runner preloads one split at a time onto the selected device. The two image arrays alone require about 10.7 GiB for 1,289 teeth in FP32. Use `--device cpu` for small checks. The synthetic demo runs without any case files.

| `--variant` | Point features | Source-image input |
|---|---|---|
| `pvcnn` | Coordinates and intensity | None |
| `attributes` | Plus a 64-channel projection | None |
| `relations` | Plus two stages of 8-neighbor aggregation | None |
| `wide` | Relations | Three orthogonal planes |
| `near` | Relations | Native 5³ block |
| `sadr` | Relations | Native block and three planes |
| `idw` | Relations | 5³ block reconstructed from sampled intensities |
| `patch32` | Relations | Native 5³ block, 32 hidden channels |
| `handcrafted` | Relations | 19 intensity and shape descriptors |

### What stays fixed

The last eight variants use a **68-channel** input to PVCNN. The first four channels retain the point coordinates and center intensity. Point attributes are projected to 64 channels and summed with enabled branches before concatenation with the original four. The input does not change width when a branch is removed.

- Center physical coordinates on the crop and divide by the center-to-corner distance. Compute the 1st and 99th percentiles, clipped mean and standard deviation from the sampled intensities. Apply the same clipping and scaling to both image ranges.
- The near block retains voxel order. The wide branch uses separable Gaussian smoothing (σ = 1.5 voxels, length 13) and 7 × 7 grids at stride three in planes XY, XZ and YZ. All reads use border replication. The 147 readings include repeated intersections.
- With `idw` and `near` the encoder is identical. The IDW control preserves sampled values. For each unsampled voxel, it takes the eight nearest sampled sites in voxel coordinates, includes all ties at the eighth distance and uses inverse squared distance weights. The reconstruction receives only crop shape, sampled coordinates and sampled intensities. The IDW comparison was exploratory.
- Train for 30 epochs with seed 42, AdamW, weight decay 0.05, cosine learning rate from 0.0002 to 0.000001, gradient norm cap 5, cross-entropy plus mean per-tooth soft Dice loss. Batch size is four. A final batch of five is split into three and two. Reflect the first two axes and the matching block and plane entries together.

### Implementation and environment

The study used PyTorch 2.10.0, CUDA 12.8, FP32 and an RTX 5090. The public code defaults to portable PyTorch scatter and grid-sampling operators. To opt into the study's PVCNN CUDA kernels on Linux, install a matching CUDA toolkit, C++ compiler and Ninja, then run:

```bash
python -m pip install ninja
SADR_CUDA_OPS=1 python -m sadr.demo --device cuda
SADR_CUDA_OPS=1 python -m sadr.run data/P0.csv runs/P0/native --dataset pulpy3d --device cuda
```

The CPU release checks cover synthetic inputs, mirrored readouts, paired metrics, forward and backward passes and a one-epoch training fixture. The bundled CUDA path has not been rebuilt during release testing. In CPU checks the repackaged and original Python model definitions produced identical shared parameters and outputs in the same environment. The original training server's initialization hashes differed from the local CPU hashes. Seed 42 alone does not guarantee identical weights, neighbors at tied distances, or numerical results across platforms. The reported numbers come from the study runs.

## 3. Predict at fixed sites

For a new, already localized tooth, save `raw`, `spacing` and `vox` in one NPZ file. Inference uses no masks. Keep the output private and choose a new filename.

```bash
python -m sadr.predict runs/P0/sadr/model.pt data/unlabeled.npz runs/prediction.npz
```

The output contains ordered indices, crop shape, probabilities, binary predictions and the saved validation threshold. Unsampled sites have no assigned class.

## 4. Evaluate and compare

`model.pt` stores the final epoch weights, variant and validation threshold. `val.npz` and `test.npz` store full-precision scores, site indices, volume shapes, local group keys and labels. Keep these files private. `metrics.json` uses fractions for Dice, AP and recall, while the published CSV tables use percentages.

- **Dice** and **Thin R** are tooth means among teeth with sampled pulp and sampled thin pulp, respectively. **FP** counts false positives per tooth across all test teeth. Per split, maximize validation mean Dice over 0.01–0.99 in 0.01 steps, choosing the largest tied threshold. Apply it unchanged to test predictions.
- **Thin AP** pools thin-pulp points against background in each split, excluding other pulp points. **R@k** is retrospective mean thin-pulp recall at a mean of k false positives per tooth. Scores tied at the budget boundary receive fractional weight. This comparison uses the test curve and does not supply a prospective threshold.
- Combine Pulpy3D folds by test-tooth count for AP and FP, and eligible tooth count for Dice and each recall measure.

For paired **thin AP** intervals, list one pair per test split, in the same order, within one dataset. The CLI reports first minus second in percentage points.

```bash
python -m sadr.compare --pair runs/P0/near/test.npz runs/P0/idw/test.npz
```

Repeat the `--pair` argument for a multi-fold analysis. Cases are resampled within each fold with 5,000 paired draws and seed 20261217. The study consumed the random stream in P0–P4, T0 order. A standalone subset such as T0 uses a fresh stream and can differ slightly in interval endpoints. Intervals quantify case sampling with one training seed.

### Reading the release tables

[Scores](../results/scores.csv) contain aggregate estimates and percentile intervals. [Contrasts](../results/contrasts.csv) use unrounded inputs and include the near × wide interaction. The AP intervals for adding planes to a block include zero on both datasets. The reduction in mean false positives at separately selected thresholds was accompanied by lower mean thin-pulp recall. The earlier baseline experiments used the same partitions, and seven development cases in the first Pulpy3D validation fold later occurred in other test folds. Independent evaluation remains important.

Rebuild the chart with `python docs/plot.py`. No case files are required.
