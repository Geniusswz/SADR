# SADR: A Source-Anchored Dual-Range Representation for Point-Wise Pulp Segmentation in CBCT

[简体中文](README.zh-CN.md) · [Results](#results) · [Data](results/README.md) · [Code](sadr/) · [Reproduction guide](docs/guide.md)

Sparse sampling can retain a point inside a narrow root canal yet miss the change in intensity across its wall. Of the 125 readings in a local CBCT block, an average of 98 on Pulpy3D and 117 on ToothFairy3 S came from voxels outside the sampled point set.

SADR uses each point’s original voxel index to read both the local block and three wider views of the same anatomy. The prediction sites stay fixed at 8,192 per tooth.

[![SADR framework. A single voxel index links a sampled point to its native-resolution block and three wider orthogonal planes. PVCNN classifies the point using the resulting 68 channels.](docs/assets/framework.png)](docs/assets/framework.png)

*Figure 2. The orange rings trace one site in a Pulpy3D tooth from the original scan through both image branches to the prediction. Pink dots mark the 153 sites classified as pulp.*

## Results

We evaluated all five methods at identical sampled sites. Reference pulp instances defined the regions on Pulpy3D (148 cases, 1,745 teeth across five folds) and reference tooth instances on ToothFairy3 S (10 held-out cases, 199 teeth).

<table>
  <thead>
    <tr>
      <th rowspan="2" align="left">Method</th>
      <th colspan="3">Pulpy3D</th>
      <th colspan="3">ToothFairy3 S</th>
    </tr>
    <tr>
      <th>Dice</th><th>Thin AP</th><th>R@15</th>
      <th>Dice</th><th>Thin AP</th><th>R@5</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>PointNet++</td>
      <td align="right">80.56</td><td align="right">69.06</td><td align="right">60.93</td>
      <td align="right">70.28</td><td align="right">31.29</td><td align="right">46.56</td>
    </tr>
    <tr>
      <td>DGCNN</td>
      <td align="right">82.02</td><td align="right">70.94</td><td align="right">64.04</td>
      <td align="right">76.23</td><td align="right">43.67</td><td align="right">55.53</td>
    </tr>
    <tr>
      <td>PTv3</td>
      <td align="right">83.99</td><td align="right">75.93</td><td align="right">70.75</td>
      <td align="right">80.18</td><td align="right">59.30</td><td align="right">66.61</td>
    </tr>
    <tr>
      <td>PVCNN</td>
      <td align="right">83.95</td><td align="right">75.84</td><td align="right">70.58</td>
      <td align="right">81.75</td><td align="right">59.14</td><td align="right">69.86</td>
    </tr>
    <tr>
      <td><strong>SADR</strong></td>
      <td align="right"><strong>86.21</strong></td><td align="right"><strong>79.74</strong></td><td align="right"><strong>77.83</strong></td>
      <td align="right"><strong>83.35</strong></td><td align="right"><strong>69.12</strong></td><td align="right"><strong>79.15</strong></td>
    </tr>
  </tbody>
</table>

Scores are percentages. Dice measures overlap at sampled sites. Thin AP is average precision for thin-pulp points against background. R@k is mean thin-pulp recall at an average of *k* false positives per tooth.

At these [matched false-positive counts](results/matched_fp.csv), SADR improved thin-pulp recall over PVCNN by 7.25 percentage points on Pulpy3D and 9.29 on ToothFairy3 S.

### Contribution of the two image inputs

In an exploratory comparison, we held the sampled points, their intensities and the near-field encoder architecture fixed. Replacing [inverse distance estimates](sadr/interpolation.py) at [unsampled positions](results/block_coverage.csv) with measured CBCT intensities increased thin-pulp AP by 2.01 percentage points on Pulpy3D and 7.35 on ToothFairy3 S.

![Paired thin-pulp AP differences. Adding a block to the planes improved AP by 2.43 and 5.20 percentage points. Adding planes to a block changed AP by −0.06 and −1.27 points.](docs/assets/effects.svg)

*Bars show paired 95% confidence intervals from 5,000 case-level bootstrap samples.* [Estimates](results/contrasts.csv) · [Plotting script](docs/plot.py)

Adding the local block improved AP even when the wider planes were available. Adding planes to the block yielded no clear AP gain. At validation-selected thresholds, the planes reduced false positives by 0.57 per tooth on Pulpy3D and 1.17 on ToothFairy3 S. Mean thin-pulp recall also fell by 0.16 and 3.95 percentage points, respectively.

## Data and implementation

[Download study data v1.0.0](https://raw.githubusercontent.com/Geniusswz/SADR/data-v1.0.0/releases/SADR-research-data-v1.0.0.zip) · [All model scores](results/scores.csv) · [Table descriptions](results/README.md)

The archive contains 11 aggregate tables and a verification script. Source scans and annotations are available through [Pulpy3D](https://ditto.ing.unimore.it/pulpy3d/) and the [ToothFairy3 challenge](https://toothfairy3.grand-challenge.org/dataset/) under their respective terms. The release excludes individual case assignments, per-point predictions and trained weights.

The [SADR encoder](sadr/model.py) combines [point relations](sadr/relations.py) and [image measurements](sadr/measurements.py) with point attributes. The backbone and CUDA operators are adapted from [PVCNN](https://github.com/mit-han-lab/pvcnn) under its [MIT license](sadr/pvcnn/LICENSE).

<details>
<summary>Run the synthetic example and verify the tables</summary>

```bash
git clone https://github.com/Geniusswz/SADR.git
cd SADR
python -m pip install -r requirements.txt
python -m sadr.demo
python results/verify.py
```

The demo uses a synthetic volume and random weights. It checks the forward pass from 8,192 input points to two class scores per point. Use `--variant near` for the local block alone or `--variant idw` for the interpolation control. Run `python -m unittest discover -s tests -v` for the test suite.

For experiments with your own crops, see [input preparation](docs/guide.md#1-prepare-single-tooth-crops), [training](docs/guide.md#2-run-a-split) and [evaluation](docs/guide.md#4-evaluate-and-compare).

</details>
