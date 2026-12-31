# SADR

**用于 CBCT 逐点牙髓分割的源图锚定双范围表征**

[English](README.md) · [快速运行](#快速运行) · [研究数据](results/README.md) · [训练与评价](docs/guide.md) · [完整指标](results/scores.csv) · [配对比较](results/contrasts.csv)

稀疏采样可能保留细根管内的点，却遗漏管壁两侧的灰度变化。SADR 保留每个点的原始体素索引，在每颗牙的 8,192 个预测位置上，从原始 CBCT 影像中读取近场细节和更大范围的解剖信息。

<img src="docs/assets/framework.png" width="100%" alt="Pulpy3D 单牙示例。近场 5 × 5 × 5 体块、宽场三个正交切面和点分支在同一位置对齐，形成 68 维表征，交由 PVCNN 逐点分类。">

**图 2**　橙圈标出 Pulpy3D 同一颗测试牙上的同一个位置。红色分支保留近场三维体块的原始分辨率，蓝色分支通过三个正交切面扩大观察范围。两者与紫色分支编码的点属性及邻点关系在该位置融合。右侧粉色点表示本例中预测为牙髓的 153 个位置。

## 快速运行

```bash
git clone https://github.com/Geniusswz/SADR.git
cd SADR
python -m pip install -r requirements.txt
python -m sadr.demo
```

示例使用合成体数据和随机初始权重，验证 8,192 个采样点如何形成 68 维输入，并得到逐点分类分数。可用 `python -m unittest discover -s tests -v` 运行测试。

## 同一位置的三类信息

| 信息来源 | 读取方式 | 主要作用 |
|---|---|---|
| [点间关系](sadr/relations.py) | 8 个最近采样邻点 | 编码位置偏移与灰度差 |
| [近场体块](sadr/interpolation.py) | 原始分辨率 5 × 5 × 5 体块 | 保留管壁附近的三维灰度排列 |
| [宽场切面](sadr/measurements.py) | 三个正交平面各取 7 × 7 个读数，步长为 3 个体素 | 扩大观察范围 |

[编码器](sadr/model.py)将各分支与基础点属性投影逐元素相加，再与原始三维坐标及中心灰度拼接，得到每点 68 维的 PVCNN 输入。

## 实验发现

[查看数据说明](results/README.md) · [下载 11 张汇总数据表与核验脚本](https://raw.githubusercontent.com/Geniusswz/SADR/data-v1.0.0/releases/SADR-research-data-v1.0.0.zip)

固定近场结构与预测点位，将未采样位置的反距离加权插值替换为 CBCT 实测灰度后，细牙髓点平均精确率（AP）在 Pulpy3D 和 ToothFairy3 S 上分别提高 **2.01 和 7.35 个百分点**。

<img src="docs/assets/effects.svg" width="100%" alt="细牙髓点 AP 差值以及 5,000 次病例级配对自助重采样得到的 95% 置信区间。">

已有宽场切面时，加入近场体块仍使细点 AP 分别提高 2.43 和 5.20 个百分点。已有近场体块时，加入宽场切面的 AP 差值区间均包含零。在各模型的验证集阈值下，宽场使每牙平均误报数分别减少 0.57 和 1.17，细点平均召回率也分别下降 0.16 和 3.95 个百分点。

| 数据集 | 模型 | 采样点 Dice | 细点 AP | 相同误报预算下的细点召回率 |
|---|---|---:|---:|---:|
| Pulpy3D | PVCNN | 83.95% | 75.84% | 70.58%（R@15） |
| Pulpy3D | **SADR** | **86.21%** | **79.74%** | **77.83%**（R@15） |
| ToothFairy3 S | PVCNN | 81.75% | 59.14% | 69.86%（R@5） |
| ToothFairy3 S | **SADR** | **83.35%** | **69.12%** | **79.15%**（R@5） |

R@k 表示每牙平均误报数为 k 时的平均细点召回率。Pulpy3D 由参考牙髓实例定位，五折共 148 例、1,745 颗牙。ToothFairy3 挑战赛 Set C 中的 S 前缀子集由参考牙齿实例定位，测试集共 10 例、199 颗牙。结果限于给定区域内已采样的位置。

## 复现范围

[英文指南](docs/guide.md)提供单牙裁剪格式、九种 PVCNN 配置、训练与区间估计命令。仓库提供实现、论文框架图、合成示例和汇总统计。原始影像请按 [Pulpy3D](https://ditto.ing.unimore.it/pulpy3d/) 和 [ToothFairy3](https://ditto.ing.unimore.it/toothfairy3/) 的条件分别申请。逐例划分、训练权重及逐点预测文件未公开。

骨干网络及 CUDA 算子基于 [PVCNN](https://github.com/mit-han-lab/pvcnn)，保留其 [MIT 许可](sadr/pvcnn/LICENSE)。
