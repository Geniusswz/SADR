<p align="center">
  <img src="docs/assets/cover.svg" width="100%" alt="SADR — A Source-Anchored Dual-Range Representation for Point-Wise Pulp Segmentation in CBCT. Schematic of a voxel shared by a local block and three wider planes.">
</p>

<p align="center">
  <a href="#quick-start"><b>Quick start</b></a> &nbsp; · &nbsp;
  <a href="#how-it-works">Method</a> &nbsp; · &nbsp;
  <a href="#results">Results</a> &nbsp; · &nbsp;
  <a href="results/README.md"><b>Research data</b></a> &nbsp; · &nbsp;
  <a href="docs/guide.md">Training guide</a> &nbsp; · &nbsp;
  <a href="README.zh-CN.md">简体中文</a>
</p>

A sparse point cloud can retain a point inside a narrow root canal while missing the intensity change across its wall. **How much of the source image should a point classifier see?** SADR keeps each sampled voxel's index so the model can read nearby CBCT intensities without adding prediction sites.

## Quick start

Run the complete forward pass on a synthetic volume. This uses random weights and requires no scans, credentials or CUDA compiler.

```bash
git clone https://github.com/Geniusswz/SADR.git
cd SADR
python -m pip install -r requirements.txt
python -m sadr.demo
```

```text
8,192 sites   →   68 features per site   →   2 logits per site
```

Try `python -m sadr.demo --variant near` for the block-only variant or `python -m sadr.demo --variant idw` for its interpolation control. Run the tests with `python -m unittest discover -s tests -v`.

## How it works

Each point keeps its coordinates, intensity and original voxel index. Three sources of evidence meet at the same location.

| Input | Readout | What it captures |
|:--|:--|:--|
| [Point relations](sadr/relations.py) | 8 nearest sampled neighbors | Spatial offsets and intensity differences |
| [Near field](sadr/interpolation.py) | 5 × 5 × 5 native-resolution block | Local intensity patterns across the canal wall |
| [Wide field](sadr/measurements.py) | 3 orthogonal 7 × 7 planes, stride 3 | Surrounding anatomy over a wider field of view |

The [encoder](sadr/model.py) sums the 64-channel projections at each point and appends the result to the four original attributes. PVCNN receives 68 channels and outputs one pair of class scores per site.

## Results

[Browse the study data](results/README.md) · [Download the 11 CSV tables and verification script](https://raw.githubusercontent.com/Geniusswz/SADR/data-v1.0.0/releases/SADR-research-data-v1.0.0.zip)

**What do unsampled voxels contribute?** With the same sites and near-field encoder, using measured intensities in place of inverse-distance interpolation raised thin-pulp average precision (AP) by **2.01 percentage points on Pulpy3D** and **7.35 on ToothFairy3 S**.

<img src="docs/assets/effects.svg" width="100%" alt="Paired changes in thin-pulp AP on Pulpy3D and ToothFairy3 S. Adding blocks to planes improved AP by 2.43 and 5.20 points. Adding planes to blocks changed AP by −0.06 and −1.27 points, with both intervals spanning zero.">

The plot shows paired 95% intervals from 5,000 case-level bootstrap draws. Adding wide-field planes to SADR-Near reduced false positives per tooth by **0.57** and **1.17**, respectively, at model-specific validation thresholds. Mean thin-pulp recall also fell by 0.16 and 3.95 percentage points.

### Point-based comparisons

| Method | Pulpy3D Dice ↑ | Thin AP ↑ | R@15 ↑ | ToothFairy3 S Dice ↑ | Thin AP ↑ | R@5 ↑ |
|:--|--:|--:|--:|--:|--:|--:|
| PointNet++ | 80.56 | 69.06 | 60.93 | 70.28 | 31.29 | 46.56 |
| DGCNN | 82.02 | 70.94 | 64.04 | 76.23 | 43.67 | 55.53 |
| PTv3 | 83.99 | 75.93 | 70.75 | 80.18 | 59.30 | 66.61 |
| PVCNN | 83.95 | 75.84 | 70.58 | 81.75 | 59.14 | 69.86 |
| **PVCNN + SADR** | **86.21** | **79.74** | **77.83** | **83.35** | **69.12** | **79.15** |

All values are percentages. R@k denotes mean thin-pulp recall at an average of k false positives per tooth. At these matched budgets, SADR improved recall over PVCNN by 7.25 and 9.29 percentage points. The [full results](results/scores.csv) also include voxel-based references and ablations.

> **Evaluation scope** · All models were evaluated at 8,192 fixed sites per tooth. Pulpy3D used reference pulp instances for localization (148 cases, 1,745 teeth across five folds). The ToothFairy3 challenge S subset used reference tooth instances (10 test cases, 199 teeth). Scores describe sampled sites in these regions. Whole-volume segmentation and automatic localization were outside the evaluation.

## Train and compare

The [reproduction guide](docs/guide.md) covers crop preparation, all nine PVCNN configurations, optional CUDA kernels, thresholds and paired analysis. The repository contains the SADR implementation and aggregate study results. Scans, private case assignments, individual predictions and pretrained weights are excluded.

```bash
python -m sadr.run data/P0.csv runs/P0/sadr --dataset pulpy3d --variant sadr
```

| Resource | Contents |
|:--|:--|
| [Data and protocol](docs/guide.md) | Study splits, crop format and training commands |
| [Evaluation](sadr/metrics.py) · [Paired AP](sadr/compare.py) | Threshold selection, ranking and resampling |
| [Scores](results/scores.csv) · [Paired differences](results/contrasts.csv) | Machine-readable estimates and confidence intervals |
| [Plot source](docs/plot.py) | Regenerate the paired comparison chart |

## Acknowledgments

We thank the [Pulpy3D](https://ditto.ing.unimore.it/pulpy3d/) and [ToothFairy3](https://ditto.ing.unimore.it/toothfairy3/) teams. The point–voxel backbone and its native CUDA operators are adapted from [MIT Han Lab's PVCNN](https://github.com/mit-han-lab/pvcnn) under the [upstream MIT license](sadr/pvcnn/LICENSE).
