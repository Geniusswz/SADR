# SADR：用于 CBCT 逐点牙髓分割的源图锚定双范围表征

[English](README.md) · [实验结果](#实验结果) · [研究数据](results/README.md) · [源代码](sadr/) · [复现指南](docs/guide.md)

稀疏采样可能保留细根管内的点，却遗漏管壁两侧的灰度变化。以预测点为中心取一个 5 × 5 × 5 的 CBCT 体块，125 个灰度读数中，Pulpy3D 平均有 98 个、ToothFairy3 S 平均有 117 个来自未采样体素。

SADR 保留每个采样点在原图中的体素索引，围绕同一位置读取原始分辨率的局部体块和三个视野更宽的正交切面。每颗牙的预测位置仍固定为 8,192 个。

[![SADR 框架。原始体素索引将采样点与近场体块、宽场正交切面对齐，PVCNN 根据每个位置的 68 维表征逐点分类。](docs/assets/framework.png)](docs/assets/framework.png)

**图 2**　橙圈标出同一采样点在原图、近场体块、宽场切面和预测结果中的位置。右侧粉色点为这颗 Pulpy3D 测试牙上被判为牙髓的 153 个位置。

## 实验结果

五种方法均在同一组采样位置上评价。Pulpy3D 用参考牙髓实例定位，五折测试共 148 例、1,745 颗牙。ToothFairy3 S 用参考牙齿实例定位，留出测试集共 10 例、199 颗牙。

<table>
  <thead>
    <tr>
      <th rowspan="2" align="left">方法</th>
      <th colspan="3">Pulpy3D</th>
      <th colspan="3">ToothFairy3 S</th>
    </tr>
    <tr>
      <th>Dice</th><th>细点 AP</th><th>R@15</th>
      <th>Dice</th><th>细点 AP</th><th>R@5</th>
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

表中数值均为百分比。Dice 衡量采样点上的分割重叠度。细点 AP 是以细牙髓点为正类、背景点为负类计算的平均精确率。R@k 表示每牙平均误报数为 k 时的平均细牙髓点召回率。

在表中给定的[相同误报预算](results/matched_fp.csv)下，SADR 相比 PVCNN 在 Pulpy3D 和 ToothFairy3 S 上的平均细牙髓点召回率分别提高了 7.25 和 9.29 个百分点。

### 近场体块与宽场切面各自的作用

在一组探索性对照中，我们固定采样点及其灰度和近场编码器结构，只改变体块内[未采样位置](results/block_coverage.csv)的灰度来源。与[反距离加权插值](sadr/interpolation.py)相比，直接读取原始 CBCT 灰度使细点 AP 在 Pulpy3D 和 ToothFairy3 S 上分别提高了 2.01 和 7.35 个百分点。

![细点 AP 配对差值。在宽场切面基础上加入近场体块，两个数据集的细点 AP 分别提高 2.43 和 5.20 个百分点。反过来加入切面时，差值分别为 −0.06 和 −1.27 个百分点。](docs/assets/effects.svg)

误差线表示 5,000 次病例级配对自助重采样得到的 95% 置信区间。[配对估计值](results/contrasts.csv) · [绘图代码](docs/plot.py)

已有宽场切面时，加入近场体块仍能提高细点 AP。已有近场体块时，加入宽场切面带来的 AP 增益并不明确。在各模型的验证集阈值下，加入宽场切面后，两个数据集的每牙平均误报数分别减少了 0.57 和 1.17，平均细牙髓点召回率也分别下降了 0.16 和 3.95 个百分点。

## 数据与实现

[下载研究数据 v1.0.0](https://raw.githubusercontent.com/Geniusswz/SADR/data-v1.0.0/releases/SADR-research-data-v1.0.0.zip) · [全部模型结果](results/scores.csv) · [数据表说明](results/README.md)

数据包包含 11 张汇总表及核验脚本。原始扫描和标注请按 [Pulpy3D](https://ditto.ing.unimore.it/pulpy3d/) 与 [ToothFairy3 挑战赛](https://toothfairy3.grand-challenge.org/dataset/)各自的条件申请。逐例划分、逐点预测文件和训练权重未公开。

[SADR 编码器](sadr/model.py)在同一位置融合点属性、[点间关系](sadr/relations.py)与[影像测量](sadr/measurements.py)。骨干网络和 CUDA 算子基于 [PVCNN](https://github.com/mit-han-lab/pvcnn)，沿用其 [MIT 许可](sadr/pvcnn/LICENSE)。

<details>
<summary>运行合成示例并核验数据表</summary>

```bash
git clone https://github.com/Geniusswz/SADR.git
cd SADR
python -m pip install -r requirements.txt
python -m sadr.demo
python results/verify.py
```

示例使用合成体数据和随机权重，检查从 8,192 个输入点到每点两个分类分数的完整前向计算。可在示例命令末尾添加 `--variant near` 运行仅近场变体，或添加 `--variant idw` 运行插值对照。运行 `python -m unittest discover -s tests -v` 可执行测试。

使用自己的单牙裁剪体时，请参阅[输入准备](docs/guide.md#1-prepare-single-tooth-crops)、[训练](docs/guide.md#2-run-a-split)和[评价](docs/guide.md#4-evaluate-and-compare)。

</details>
