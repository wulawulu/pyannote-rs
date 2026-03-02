# pyannote-rs 学习与复习笔记

这份笔记总结了对 `pyannote-rs` 代码库的初步调研、核心组件功能以及与 Python 版性能差异的分析。

## 1. 目录结构与 `crates` 文件夹
- **`crates/knf-rs`**: 这是项目的基础设施层。
  - **`sys/` (sys-crate)**: 负责底层 C/C++ 互操作。包含了 `kaldi-native-fbank` (KNF) 的源码及 C 包装层 (`knfc`)。
  - **`src/`**: 对底层 FFI 进行 Rust 风格的安全封装。
- **作用**: KNF 是“耳朵”，负责将物理声波（PCM）转化为数学特征（梅尔频谱），是所有 AI 模型的输入前端。

## 2. kaldi-native-fbank (KNF) 核心逻辑
- **性质**: 属于 **DSP（数字信号处理）**。基于确定的数学公式（FFT、梅尔滤波等），不需要训练。
- **对比 AudioVAE**: 
  - KNF 是**数学工具**，产出梅尔频谱（Spectrogram）。
  - AudioVAE 是**神经网络**，产出潜空间编码（Latent Token/Embedding）。
  - 在本项目中，KNF 的输出是后续 Embedding 模型（声纹识别）的输入原料。

## 3. 核心模块分工：`segment` vs `embedding`
- **`segment.rs` (切蛋糕)**:
  - **任务**: 语音活动检测 (VAD) / 分割。
  - **输入**: 原始音频波形 (`i16`/`f32` 采样点)。
  - **逻辑**: 直接处理波形（通常模型自带 SincNet 层），识别“谁在什么时候说话”。
  - **返回**: 包含开始时间、结束时间和对应音频片段的 `Segment` 列表。
- **`embedding.rs` (提取指纹)**:
  - **任务**: 声纹特征提取。
  - **关键步骤**: 必须调用 `knf_rs` 将 `Segment` 中的音频片段转为**梅尔频谱**。
  - **输出**: 一个高维向量（Embedding），代表该说话人的身份特征。

## 4. 与 Python 版 (`pyannote-audio`) 的差距分析
虽然模型（如 `segmentation-3.0`）已经相同，但 Rust 版目前只是基础 Demo，效果差异主要源于 **Pipeline（流水线）逻辑** 的缺失：

### 核心改进方向：
1.  **滑动窗口聚合 (Sliding Window Aggregation)**:
    - **现状**: 简单切块独立推理，边缘识别差。
    - **目标**: 实现重叠窗口滑动推理，并对重叠区域进行概率加权平均。
2.  **后处理算法 (Post-processing)**:
    - **双阈值判定**: 引入 `onset`（开启）和 `offset`（关闭）阈值。
    - **噪声过滤**: 过滤掉短于 `min_duration_on` 的伪语音片段。
3.  **全局聚类 (Global Clustering)**:
    - **目标**: 收集全篇 Embedding，运行凝聚层次聚类（AHC），实现自动识别说话人数量并合并相同身份。

## 5. 结论
直接移植 Python 版本的 Pipeline 逻辑到 Rust 是提升效果的最快路径。核心难点不在模型，而在对 Tensor 输出的平滑处理与时域聚合逻辑。
