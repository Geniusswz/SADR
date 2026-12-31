# SADR · Research data

**Version 1.0.0** &nbsp; · &nbsp; [Download the data ZIP](https://raw.githubusercontent.com/Geniusswz/SADR/data-v1.0.0/releases/SADR-research-data-v1.0.0.zip) &nbsp; · &nbsp; [Analysis code](https://github.com/Geniusswz/SADR/tree/data-v1.0.0) &nbsp; · &nbsp; [Study protocol](https://github.com/Geniusswz/SADR/blob/data-v1.0.0/docs/guide.md)

Supporting data for *SADR: A Source-Anchored Dual-Range Representation for Point-Wise Pulp Segmentation in CBCT*.

These 11 UTF-8 CSV tables report aggregate data from the study runs. They support reaggregation of the test metrics, numerical verification of the main comparisons and reconstruction of the precision–recall and matched-false-positive curves. Download the ZIP or browse the tables below.

## Start here

| Data file | Rows | Content |
|:--|--:|:--|
| [Cohorts](cohorts.csv) | 2 | Reference regions, test samples, median crop dimensions, prevalence and coverage |
| [Splits](splits.csv) | 6 | Case and tooth counts and metric denominators per split |
| [Fold scores](fold_scores.csv) | 84 | 14 models or configurations × 6 splits, including validation thresholds |
| [Overall scores](scores.csv) | 224 | Test metrics with case-level 95% intervals |
| [Paired contrasts](contrasts.csv) | 320 | Model differences and the near × wide interaction with paired 95% intervals |
| [Sensitivity](sensitivity.csv) | 40 | Thin-pulp AP contrasts after exclusions or leave-one-case-out analysis |
| [Precision–recall curves](precision_recall.csv) | 5,010 | Five methods per dataset, 501 recall grid points per curve |
| [Matched FP curves](matched_fp.csv) | 3,010 | Mean thin-pulp recall at 301 false-positive budgets per curve |
| [Efficiency](efficiency.csv) | 16 | Processing times and peak GPU memory on an RTX 5090 |
| [Block coverage](block_coverage.csv) | 2 | Sampled and unsampled readings in the near-field inputs |
| [Mean profiles](profile_means.csv) | 20 | Exploratory aggregate intensity profiles for measured and interpolated blocks |

Run `python verify.py` in this directory with Python 3.8 or newer. It uses only the standard library. It checks [file integrity](SHA256SUMS), fold aggregation, contrasts, curve grids, matched-recall values and block counts. To regenerate the paired AP graphic from the repository root, run `python docs/plot.py`.

## Evaluation population

Each tooth supplies **8,192 prediction sites**, drawn uniformly without replacement inside a reference-defined region. The same ordered sites are used across models. Pulpy3D uses a reference pulp instance for localization. ToothFairy3 S uses a reference tooth instance. The box is expanded by eight voxels per side and clipped at scan boundaries. Results describe predictions on sampled sites within these regions. Automatic localization and full-volume coverage are outside this evaluation.

- **Pulpy3D** uses case-level cross-validation. P0 through P4 contain disjoint held-out sets totaling 148 cases and 1,745 teeth. A case can occur in other folds' training or validation sets.
- **ToothFairy3 S** is the S-prefixed subset of Set C of the ToothFairy3 challenge dataset. T0 is the study's holdout of 10 cases and 199 teeth. The challenge's hidden test set was not used.

In `cohorts.csv` crop dimensions are axis-wise medians in voxels. The two prevalence percentages use all sampled sites. The last column is mean per-tooth thin-pulp sampling coverage among regions containing reference thin pulp, counting zero hits as zero. Cohort percentages retain the precision reported in the manuscript.

## Metrics and analysis

| Key | Interpretation |
|---|---|
| `Dice` | Mean sampled-point Dice over teeth with at least one sampled pulp point |
| `AP` | Thin-pulp average precision. Pool thin-pulp positives and background negatives within a split, excluding other pulp points |
| `ThinR` | Mean thin-pulp recall over teeth with at least one sampled thin-pulp point |
| `FP` | Mean background false positives per tooth, using every test tooth |
| `recall` | Mean recall for all pulp, using the Dice-eligible teeth |
| `R@k` | Retrospective mean thin-pulp recall at a mean of k false positives per tooth |

Scores are percentages except FP (counts per tooth). Differences use percentage points (pp) or FP per tooth. Thresholds use the 0–1 probability scale. Blank cells indicate quantities not tabulated for that setting. Each model's validation threshold maximized mean tooth Dice over 0.01 to 0.99 in 0.01 steps, taking the highest tied threshold. That threshold determined test Dice, ThinR, FP and recall. AP and R@k are derived from continuous scores. R@k allows fractional inclusion of tied scores at a budget boundary.

For Pulpy3D, weight fold AP and FP by test tooth count. Weight Dice and recall by `dice_teeth`, and ThinR and R@k by `thin_recall_teeth`. Curves use the corresponding weights on a shared grid. Sampled curve points are for plotting. AP was computed at all distinct positive scores, so integrating the plotting grid can give different values.

Point estimates and intervals use the original unrounded predictions. Each contrast subtracts the second configuration from the first. The interaction is (SADR − SADR-Near) − (SADR-Wide − Relations). Percentile intervals use 5,000 case-level bootstrap draws within splits, with seed 20261217 and common case draws for the models in each pair. They reflect case variability with one training seed. The released tables do not permit new case-level resampling.

Sensitivity contrasts are computed on saved predictions, without retraining. For Pulpy3D, seven development cases from fold 0 were excluded from pooled testing, leaving 141 cases. For ToothFairy3 S, only the minimum and maximum across ten nine-case analyses are shared. Those extrema are not confidence limits.

## Reading the controls

**Relations** uses point attributes and interpoint relations. **SADR-Near** adds a 5 × 5 × 5 native-resolution block. **SADR-Wide** adds three smoothed orthogonal planes to Relations. **SADR** combines both inputs. **SADR-Near-IDW** retains the near-field architecture and sampled intensities, replacing unsampled values by inverse-distance weighting over the eight closest sampled sites in voxel coordinates, including all ties at the eighth distance. The weights are proportional to inverse squared distance. This comparison was exploratory.

In the block coverage table, each occurrence of a voxel is counted, including repeats from overlapping blocks and replicated boundaries. A block contains 125 readings. The mean profiles are a supplementary diagnostic, averaged over directed five-voxel lines centered on sampled thin-pulp sites with a complete block. The first outward voxel must be unsampled background and the second must be background. All six signed axial directions are considered. A center can contribute multiple profiles. Intensities are standardized within the crop using sampled-point statistics. These are pooled means, without individual profiles or coordinates.

**Efficiency** starts with an in-memory crop and sampling indices and ends with point probabilities. The figures exclude disk reads, localization, cropping and index generation. Each split used ten warm-up passes. The timing column gives the median per tooth and memory is the maximum GPU allocation. AMP denotes mixed precision. The two voxel references retain the rounded Appendix C values. Parameter counts are given for the six point-model timing comparisons.

## Data access and attribution

The source images and annotations are distributed by the [Pulpy3D project](https://ditto.ing.unimore.it/pulpy3d/) and the [ToothFairy3 challenge](https://toothfairy3.grand-challenge.org/dataset/). Access requires registration with the providers and is subject to their respective terms and citation requirements. This release contains study-level aggregates only. Source scans, segmentation masks, private case mappings, individual voxel indices, per-point predictions and model weights are excluded.

**Versioned record** · [SADR research data, v1.0.0](https://github.com/Geniusswz/SADR/tree/data-v1.0.0/results). Please identify this version when referring to the tables.
