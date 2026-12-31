<p align="center">
  <img src="docs/assets/cover.svg" width="100%" alt="SADR 源图锚定双范围点表征，近场体块和三张正交切面共用一个原始体素索引。">
</p>

<p align="center">
  <a href="README.md">English</a> &nbsp; · &nbsp;
  <a href="docs/guide.md">训练与评价</a> &nbsp; · &nbsp;
  <a href="results/README.md">研究数据</a> &nbsp; · &nbsp;
  <a href="results/scores.csv">完整指标</a> &nbsp; · &nbsp;
  <a href="results/contrasts.csv">配对比较</a>
</p>

# SADR 用于 CBCT 逐点牙髓分割的源图锚定双范围表征

稀疏采样可能保留细根管内的一个点，却遗漏管壁两侧的灰度变化。**如果每颗牙只能预测 8,192 个位置，每个位置还能利用多少影像信息？**

SADR 保留采样点在原始 CBCT 裁剪体中的体素索引。在预测位置固定的条件下，模型既能利用点间关系，也能读取未采样位置的灰度。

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

[英文指南](docs/guide.md)提供单牙裁剪格式、九种 PVCNN 配置、训练与区间估计命令。仓库只提供实现、合成示例和汇总统计。真实影像请按 [Pulpy3D](https://ditto.ing.unimore.it/pulpy3d/) 和 [ToothFairy3](https://ditto.ing.unimore.it/toothfairy3/) 的条件分别申请。原始逐例划分、训练权重及逐点预测未公开。

骨干网络及 CUDA 算子基于 [PVCNN](https://github.com/mit-han-lab/pvcnn)，保留其 [MIT 许可](sadr/pvcnn/LICENSE)。
