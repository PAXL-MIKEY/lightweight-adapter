# 面向时序动作检测的轻量级时序 Adapter 方法研究：局部动态增强与 Liquid 时间衰减分析

## 摘要

时序动作检测需要在未裁剪视频中同时识别动作类别并定位动作起止边界。现有基于预提取特征的检测方法计算成本较低，但在高 tIoU 阈值下仍容易受到边界定位误差影响。为探索轻量时序增强模块对动作检测性能的作用，本文以 ActionFormer 为基准模型，在 THUMOS14 数据集的 I3D 预提取特征上比较普通 Conv Adapter、Liquid Adapter v1 以及残差尺度修正后的 Liquid Adapter v2。

实验结果表明，轻量时序 Adapter 能够有效增强 ActionFormer 的时序建模能力。Conv Adapter 将 Avg mAP 从 63.87% 提升至 64.70%，取得整体最优结果；Liquid Adapter v2 在 `λ=1` 时取得 64.60% 的 Avg mAP，并在 mAP@0.6 和 mAP@0.7 上分别达到 55.90% 和 39.05%，为所有实验设置中的最优高 tIoU 结果。相比 baseline，Liquid v2 `λ=1` 仅增加约 1.81% 参数量，却将 mAP@0.7 提升 2.18 个百分点。进一步的 λ 初始化消融表明，在 THUMOS14 场景下，较强的局部动态注入相比过强的历史状态保留更有利于高精度动作边界定位。

关键词：时序动作检测；ActionFormer；轻量级 Adapter；Liquid 时间衰减；边界定位

## 1 引言

视频理解任务不仅需要识别视频中出现的动作类别，还需要判断动作发生的具体时间范围。时序动作检测正是面向这一需求的核心任务，其目标是在未裁剪视频中预测动作类别及其起止时间。与动作分类相比，时序动作检测对模型的时间建模能力提出了更高要求：模型既要理解较长时间范围内的动作语义，又要捕捉动作边界附近的细粒度变化。

近年来，基于预提取视频特征的时序动作检测方法在 THUMOS14 等数据集上取得了稳定性能。ActionFormer 通过多尺度时序特征建模和 anchor-free 检测头，实现了较强的动作定位能力。然而，高 tIoU 阈值下的 mAP 对边界偏差更加敏感，若模型无法精确判断动作开始和结束位置，mAP@0.6、mAP@0.7 等指标会明显下降。对于显存和计算资源有限的实验环境，从原始视频端到端训练大型视频模型并不现实，因此在预提取特征上设计轻量、可插拔的时序增强模块具有较高实用价值。

本文围绕两个问题展开研究：

1. 在 ActionFormer 的多尺度时序特征后加入轻量 Adapter，是否能够稳定提升时序动作检测性能？
2. 引入 Liquid 时间衰减机制后，模型是否能在高 tIoU 边界定位指标上获得额外收益？

为回答上述问题，本文首先设计普通 Conv Adapter，通过局部一维卷积、门控机制和残差连接增强时序特征；随后引入 Liquid-inspired 时间衰减权重，探索可学习衰减机制在动作边界定位中的作用；最后通过 λ 初始化消融，分析历史状态保留与局部动态注入之间的平衡关系。

本文贡献如下：

1. 在 OpenTAD/ActionFormer 框架下构建了完整的轻量时序 Adapter 实验链路，包含 baseline、Conv Adapter、Liquid Adapter v1/v2 及 λ 初始化消融。
2. 证明轻量局部时序增强能够稳定提升 ActionFormer 的整体性能，其中 Conv Adapter 在 Avg mAP 上取得最优结果。
3. 发现 Liquid Adapter v2 在较强局部动态注入设置下取得最优高 tIoU 指标，说明 Liquid 时间衰减机制对精细边界定位具有潜在价值。
4. 提供了统一的实验配置和开源实现方案，使本文实验过程具备可复现性，并为后续轻量时序增强模块研究提供可扩展基线。

## 2 相关工作

### 2.1 时序动作检测

时序动作检测方法通常可以分为候选片段生成、anchor-based、anchor-free 和 Transformer-based 等路线。早期方法多采用生成候选片段再分类回归的两阶段流程，后续方法逐渐转向直接预测动作类别和边界偏移的端到端检测框架。近年来，Transformer 结构被用于建模长程时序依赖，多尺度特征结构也被广泛用于处理不同时长的动作实例。ActionFormer 是具有代表性的 anchor-free 时序动作检测方法，能够基于预提取特征进行高效训练和评测，因此本文选择其作为实验 baseline。

### 2.2 轻量级时序特征增强

预提取特征通常已经包含较强语义信息，但对动作边界附近的局部变化表达仍可能不足。轻量级时序增强模块可以在较小参数增量下补充局部时间建模能力。常见设计包括一维卷积、深度可分离卷积、门控融合和残差连接等。本文中的 Conv Adapter 即基于这一思路构建，用于验证“额外局部卷积增强”本身对 ActionFormer 的贡献。

### 2.3 Liquid 时间衰减思想

Liquid Neural Network 和 Liquid Time-constant Network 的核心思想是通过可学习时间常数建模动态系统状态变化。完整连续时间建模通常需要更复杂的状态更新或微分方程求解，而本文关注的是面向时序动作检测的轻量化迁移。因此，本文采用 liquid-inspired 设计，通过可学习时间衰减参数 `λ` 控制原始状态保留和局部动态注入的强度。该设计不依赖 ODE 求解，计算成本低，适合在预提取特征场景中作为可插拔 Adapter 进行验证。

## 3 方法

### 3.1 Baseline：ActionFormer

本文以 ActionFormer 为基准模型。输入为 THUMOS14 视频的 I3D two-stream 预提取特征，通道数为 2048。模型首先通过投影层将输入映射到 512 维，再经过多尺度 FPN 结构生成不同时间分辨率的特征，最后由检测头完成动作分类与边界回归。

整体流程如下：

```text
I3D Features -> Projection -> FPN -> ActionFormer Head -> Classification + Boundary Regression
```

本文将 Adapter 插入 FPN 输出之后、检测头之前，使其直接作用于统一通道数的多尺度时序特征。

### 3.2 Conv Temporal Adapter

Conv Adapter 是本文的普通卷积对照模块，用于判断性能提升是否主要来自额外局部卷积建模。该模块包含深度一维卷积、逐点一维卷积、归一化、GELU 激活、门控分支和残差连接。给定输入特征 `x`，局部分支生成 `local`，门控分支生成 `gate`，输出为：

```text
out = x + gate * local
```

这一设计完整保留原始特征，同时以残差方式注入局部时序增强信息。由于 Conv Adapter 与 Liquid Adapter 的参数量几乎一致，因此它也是判断 Liquid 衰减机制是否带来额外收益的重要公平对照。

### 3.3 Liquid Temporal Adapter v1

Liquid Adapter v1 在局部卷积分支基础上引入可学习时间衰减权重：

```text
alpha = exp(-softplus(lambda) * dt)
out = alpha * x + (1 - alpha) * gate * local
```

其中，`lambda` 为可学习参数，`dt` 为时间步长。`alpha` 越大，模型越倾向于保留原始状态；`1 - alpha` 越大，模型越倾向于注入局部动态。

然而，v1 存在一个尺度问题：当 `lambda=0` 时，`alpha` 约为 0.5，原始特征 `x` 会被削弱一半；而 Conv Adapter 的形式是 `x + gate * local`，完整保留了原始特征。因此，v1 与 Conv Adapter 的输出尺度并不完全公平。

### 3.4 Liquid Temporal Adapter v2

为修正 v1 的残差尺度问题，本文设计 Liquid Adapter v2：

```text
alpha = exp(-softplus(lambda) * dt)
liquid_weight = 2 * (1 - alpha)
out = x + liquid_weight * gate * local
```

当 `lambda=0` 时，`alpha` 约为 0.5，`liquid_weight` 约为 1，此时 v2 的初始输出尺度接近 Conv Adapter 的 `x + gate * local`。因此，Liquid v2 能够在更公平的残差尺度下验证 Liquid 时间衰减机制的实际作用。

### 3.5 λ 初始化消融

为了分析时间衰减强度对检测性能的影响，本文对 Liquid v2 设置三种 λ 初始化：

| 初始化 | 倾向 | 可能影响 |
|---:|---|---|
| -1 | 更保留历史状态 | 可能有利于平滑时序建模 |
| 0 | 历史保留与局部动态较平衡 | 默认设置 |
| 1 | 更强调局部动态注入 | 可能有利于动作边界定位 |

通过该消融，可以观察 THUMOS14 上模型更受益于历史状态保留还是局部动态增强。

## 4 实验设置

### 4.1 数据集与输入特征

实验使用 THUMOS14 数据集，并采用 I3D two-stream 预提取特征。该设置避免从原始视频端到端训练大型视频模型的高成本，更适合在中等显存设备上复现实验。

### 4.2 训练配置

所有主要实验均采用相同训练设置，以保证公平比较。训练 20 个 epoch，batch size 为 1，优化器为 AdamW，学习率为 `5e-5`，weight decay 为 `0.05`，学习率策略为 LinearWarmupCosineAnnealingLR，warmup epoch 为 3。验证和测试 batch size 均为 1，并使用相同后处理和评测协议。

### 4.3 评价指标

实验报告 tIoU 阈值 0.3、0.4、0.5、0.6、0.7 下的 mAP，并计算 Avg mAP。较高 tIoU 阈值下的 mAP 对动作边界偏差更敏感，因此可用于观察模型的精细边界定位能力。

## 5 实验结果

### 5.1 主结果

| 方法 | Params | mAP@0.3 | mAP@0.4 | mAP@0.5 | mAP@0.6 | mAP@0.7 | Avg mAP |
|---|---:|---:|---:|---:|---:|---:|---:|
| ActionFormer Baseline | 29,251,612 | 82.48 | 76.80 | 68.12 | 55.10 | 36.87 | 63.87 |
| + Liquid Adapter v1 | 29,780,508 | 82.33 | 78.12 | 69.03 | 54.80 | 37.94 | 64.44 |
| + Conv Adapter | 29,779,996 | 82.50 | 77.46 | 69.19 | 55.56 | 38.77 | **64.70** |
| + Liquid Adapter v2, λ=1 | 29,780,508 | 81.65 | 77.13 | **69.25** | **55.90** | **39.05** | 64.60 |

从表中可以看出，三种 Adapter 均相对 baseline 带来提升，说明在 ActionFormer 的多尺度时序特征后加入轻量增强模块是有效的。Conv Adapter 的 Avg mAP 为 64.70%，相比 baseline 提升 0.83 个百分点，是整体性能最优设置。这说明局部卷积增强对时序动作检测具有直接、稳定的收益。

Liquid Adapter v1 的 Avg mAP 为 64.44%，相比 baseline 提升 0.57 个百分点，但其 mAP@0.6 略低于 baseline。结合方法分析，这可能与 v1 中 `alpha * x` 对原始特征的缩放有关。经过残差尺度修正后，Liquid Adapter v2 的高阈值表现明显改善。特别是 `λ=1` 时，Liquid v2 在 mAP@0.5、mAP@0.6 和 mAP@0.7 上分别达到 69.25%、55.90% 和 39.05%，其中 mAP@0.6 和 mAP@0.7 均为所有方法中最优。

需要注意的是，Liquid v2 `λ=1` 的 Avg mAP 仍略低于 Conv Adapter 0.10 个百分点，因此不能得出 Liquid 全面优于普通卷积 Adapter 的结论。更稳妥的解释是：Conv Adapter 在整体检测性能上最强，而 Liquid v2 在高 tIoU 边界定位上表现出更强潜力。

### 5.2 λ 初始化消融

| Liquid v2 设置 | Avg mAP | mAP@0.6 | mAP@0.7 | 说明 |
|---|---:|---:|---:|---|
| λ=-1 | 64.35 | 55.00 | 37.66 | 更偏保留历史，效果较弱 |
| λ=0 | 64.44 | 55.69 | 38.66 | 默认平衡 |
| λ=1 | **64.60** | **55.90** | **39.05** | 更强局部动态注入，高 tIoU 最优 |

λ 初始化消融表明，`λ=1` 是三种 Liquid v2 设置中表现最好的初始化方式。与 `λ=0` 相比，`λ=1` 在 Avg mAP 上提升 0.16 个百分点，在 mAP@0.6 和 mAP@0.7 上分别提升 0.21 和 0.39 个百分点。与 `λ=-1` 相比，`λ=1` 的高阈值优势更加明显，mAP@0.6 和 mAP@0.7 分别提升 0.90 和 1.39 个百分点。

这说明在 THUMOS14 场景下，模型更受益于较强局部动态注入，而不是更强历史状态保留。由于高 tIoU 指标对动作边界误差更敏感，`λ=1` 的优势也表明 Liquid 时间衰减机制可能有助于动作起止边界附近的细粒度动态表达。

### 5.3 参数量分析

Baseline 参数量为 29,251,612，Conv Adapter 参数量为 29,779,996，Liquid Adapter v2 参数量为 29,780,508。相比 baseline，Liquid Adapter v2 仅增加 528,896 个参数，增幅约为 1.81%。Conv Adapter 与 Liquid Adapter v2 的参数规模几乎一致，因此二者的差异主要来自模块机制，而不是参数量差异。

## 6 讨论

### 6.1 Conv Adapter 的稳定性

Conv Adapter 采用完整残差连接和局部卷积增强，输出形式直接且稳定。对于 THUMOS14 中较多边界变化明显的动作片段，局部卷积能够补充动作片段附近的短期动态信息，因此 Conv Adapter 取得最高 Avg mAP 是合理的。

### 6.2 Liquid v2 的边界定位潜力

Liquid v2 在保留完整残差的基础上，通过 `liquid_weight` 调节局部动态注入强度。当 `λ=1` 时，模型更强调局部动态，因此更容易捕捉动作边界附近的快速变化。这解释了为什么 Liquid v2 `λ=1` 虽然 Avg mAP 略低于 Conv Adapter，却在 mAP@0.6 和 mAP@0.7 上取得最优结果。

### 6.3 负结果的意义

实验并未证明 Liquid 时间衰减机制全面优于普通 Conv Adapter。相反，Conv Adapter 在整体 Avg mAP 上仍是最强方法。这一结果说明，在当前设计下，额外局部卷积增强是主要性能来源之一。但 Liquid v2 在高 tIoU 指标上的优势表明，Liquid 衰减机制可能更适合提升精细边界定位，而不是全面提升所有 tIoU 区间的平均性能。

### 6.4 局限性

本文仍存在以下局限：

1. 实验仅在 THUMOS14 和 I3D 预提取特征上完成，尚未验证在更多数据集和特征类型上的泛化能力。
2. 当前实验未进行多随机种子重复训练，因此结果仍可能受到训练随机性的影响。
3. Liquid Adapter 采用的是轻量化 liquid-inspired 形式，并非完整连续时间 Liquid Neural Network。
4. λ 实验仅分析初始化设置，尚未进一步统计训练后 λ 的分布，也未设计类别相关或边界感知的动态 λ。

## 7 复现性说明

为保证实验可复现性，本文在相同数据划分、输入特征、训练轮数、优化器、学习率策略和后处理设置下比较不同 Adapter 结构。所有模型均基于相同 ActionFormer baseline 实现，Adapter 仅替换多尺度时序特征后的增强模块，其余训练与评测协议保持一致。本文所用配置文件、Adapter 实现和结果汇总可随项目代码一并开源，用于复现实验结果并支持后续方法扩展；数据文件与模型权重等大体积工程材料不作为论文正文内容展开。

## 8 结论

本文基于 OpenTAD/ActionFormer，在 THUMOS14 I3D 预提取特征上系统研究了轻量级时序 Adapter 对时序动作检测的影响。实验结果表明，轻量 Adapter 能够有效提升 ActionFormer 的检测性能，其中 Conv Adapter 在整体 Avg mAP 上取得最佳结果。进一步引入 Liquid 时间衰减机制后，Liquid Adapter v2 在 `λ=1` 设置下取得最优 mAP@0.6 和 mAP@0.7，说明较强局部动态注入有助于提升高精度动作边界定位。

总体而言，本文实验支持如下结论：普通局部卷积 Adapter 是简单有效的整体性能增强方法；Liquid 时间衰减机制虽然尚未全面超过 Conv Adapter，但在高 tIoU 边界定位方面表现出潜在价值。后续工作可进一步探索动态时间衰减、边界感知 Adapter、多随机种子验证以及跨数据集泛化能力。

## 参考文献占位

[1] THUMOS Challenge / THUMOS14 dataset.

[2] ActionFormer: Localizing Moments of Actions with Transformers.

[3] OpenTAD: A Unified Framework and Comprehensive Study of Temporal Action Detection.

[4] I3D / Two-Stream Inflated 3D ConvNet feature extraction.

[5] Liquid Time-constant Networks / Liquid Neural Networks.



