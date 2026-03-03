Spec：提升 pyannote-rs diarization 效果（对齐 pyannote pipeline 的关键缺失）
1. 背景与目标
1.1 背景

现有 pyannote-rs：

segmentation / embedding 均可用 ONNX+ORT 推理

但 segmentation 推理与后处理严重简化（不重叠窗口、无 overlap-add、argmax 退化成 VAD、缺少后处理、缺少多轨道到全局 speaker 的逻辑）

speaker 归类是在线 cosine 阈值匹配，缺少全局聚类与时间平滑

1.2 目标（按优先级）

P0（必须完成，立刻提升效果）

segmentation 输入归一化（i16 → float32, [-1,1]）

统一采样率到 16k（若输入不是 16k）

segmentation 滑动窗口 + overlap-add 融合（支持可配置 duration/step）

segmentation 后处理（阈值、滞回、min_duration_on/off、填洞、去毛刺）

segmentation 输出从 argmax 改为 多轨道概率阈值化（支持 3 轨 local0/1/2）

P1（强烈建议完成，解决“全局说话人”）
6) embedding 改为按 (window, track) 提取（或按“同质段/轨道段”提取），并支持 exclude_overlap
7) 用全局聚类（先 AHC）替换在线 cosine 匹配
8) 做时间平滑（最小 turn、gap merge、避免高频抖动）

P2（可选，后续里程碑）
9) 更接近 community-1：引入 PLDA 打分与 VBx 类时序重分配（此 spec 不强制）

1.3 非目标

不要求 1:1 复刻 pyannote 的 Python 代码结构

不要求立刻实现 VBx/PLDA（但留好接口）

2. 约束与已知信息
2.1 segmentation ONNX（导出脚本）

导出脚本 export_onnx.py：

输入名：input

输出名：output

dummy input: torch.zeros(3,1,160000)

dynamic axes: "input": {0:"B",1:"C",2:"T"}

实现要求：推理前必须在运行时读取 ONNX 输出 tensor 的 shape，适配不同导出版本（避免 hardcode）。

2.2 参考 pipeline（community-1）

config 显示：

embedding_exclude_overlap = true

clustering = VBxClustering

plda = $model/plda

clustering threshold=0.6、Fa=0.07、Fb=0.8

segmentation.min_duration_off = 0.0

实现策略：本项目先做“简化替代”：AHC + cosine 距离 + 时间平滑；但保留可插拔接口以便未来替换为 VBx/PLDA。

3. 设计概览（架构）
3.1 数据流（新版）

读 wav → （如需要）重采样到 16k → float32 归一化 [-1,1]

segmentation sliding windows（duration, step）

对每个窗口跑 segmentation ONNX，得到 window_scores（frames × tracks 或等价维度）

overlap-add 融合回全局 global_scores（global_frames × tracks）

对每个 track：binarize + 后处理 → 得到 track_activity（片段列表）

形成 “同质段实例” 集合（建议：以 track_activity 段为主；必要时进一步切小）

对每个实例提 embedding（embedding ONNX）

全局聚类（AHC） → cluster_id

将 cluster_id 映射为全局 speaker（SPEAKER_00...）

基于实例的时间范围重建 speaker segments，做时间平滑输出 RTTM/JSON

4. 具体改动项与验收标准
P0-1：segmentation 输入归一化（必须）

改动

segmentation 推理输入由 i16 as f32 改为 x as f32 / 32768.0，并可选 clamp 到 [-1,1]

保证 embedding 与 segmentation 的音频预处理一致

验收

在相同音频上，segmentation 输出不再出现极端饱和/全 0/全 1（需提供一个 debug 模式打印输出分布：min/max/mean）

单元测试：对 i16=32767 输入，归一化后 ≤ 1.0；对 -32768 输入为 -1.0

P0-2：重采样到 16k（必须，若输入非 16k）

改动

增加 AudioPreprocessor：

输入：wav(i16) + sample_rate

输出：Vec<f32> + 16000

默认强制输出 16k；如输入已是 16k，零拷贝/最小拷贝

crate 建议

优先：rubato（纯 Rust，质量稳定）

备选：samplerate（依赖 libsamplerate）

验收

任何输入 sample_rate（8k/44.1k/48k）都能输出 16k

波形长度符合比例（允许微小误差）

基准：重采样耗时可接受（提供 benchmark 可选）

P0-3：segmentation sliding window + overlap-add（必须）

改动

将当前“每 10s 一刀不重叠”改为：

参数：seg_duration_s（默认 10 或 30）、seg_step_s（默认 0.5 或 3）

产生窗口：[start, start+duration)，start 递增 step，最后补齐尾部

每个窗口跑 ONNX 得到 scores_win[frames, tracks]

将 scores_win 对齐到全局帧索引，做 overlap-add：

权重窗：默认 Hann 或 triangular

输出：scores_global[global_frames, tracks] + weight_global[global_frames]

最后 scores_global /= weight_global

关键实现点

不硬编码 frames_per_second：从模型输出与输入长度推导，或用模型元数据配置

需要一个 FrameMapper：将“窗口输出帧索引”映射到全局帧索引

验收

对任意时刻 t，至少被 ⌈duration/step⌉ 个窗口覆盖（除边界）

debug：随机抽 3 个时间点，打印覆盖窗口数与融合前后均值

P0-4：binarize 与后处理（必须）

改动
对每个 track 的 scores_global[:,track]：

阈值化：支持 threshold_on 和 threshold_off（滞回）

后处理参数：

min_duration_on_s

min_duration_off_s

merge_gap_s（可选）

输出 Vec<Segment {start_s, end_s}>

验收

单元测试：给定一个人工的概率序列，验证填洞/去毛刺结果

运行示例：输出 segment 数量不会随噪声帧无限增长（上限明显下降）

P0-5：多轨道概率阈值化（local0/local1/local2）（必须）

改动

不再用 argmax 将 segmentation 退化为 VAD

解析输出 tensor：

支持常见格式：

[B, frames, tracks]

[B, tracks, frames]

[frames, tracks]

统一转换成内部格式：scores_win[frames, tracks]

对 tracks 逐条后处理，允许同一时刻多 track 同时 active（用于重叠说话）

验收

能在 debug 模式下打印每个 track 的 active 占比、段数量

对含重叠的音频（可用合成音），能出现同一时间多 track active

5. P1：全局说话人（embedding + 聚类 + 重建）
P1-6：embedding 实例定义与 exclude_overlap

改动

定义 EmbeddingInstance：

segment: Segment（全局时间）

track_id: usize（0..2）

audio_slice: &[f32]（对应时间范围）

mask_overlap: Option<...>（如果同刻多 track active，则可排除 overlap 帧）

exclude_overlap=true 时：从实例中剔除“同一时刻 >1 track active”的帧（或直接跳过该实例，若剩余太短）

验收

实例最短时长不足（如 < 0.5s）则跳过并记录统计

输出 embedding 的数量与覆盖时长合理

P1-7：AHC 全局聚类（替换在线 cosine 匹配）

改动

计算 embedding 两两距离：dist = 1 - cosine_sim

使用 AHC（凝聚聚类）：

可选 crate：kodama（建议）

linkage：average/complete（二选一，默认 average）

cut 策略：

若用户提供 num_speakers：切成固定簇数

否则使用阈值 cluster_threshold（默认先给 0.6 的近似含义，但注意 cosine 距离与 pyannote 阈值不等价，需要调参）

验收

长音频不再“越跑 speaker 越多”

对简单 AB 轮换样例，聚类结果为 2 人且稳定

P1-8：时间平滑与重建输出

改动

将 cluster_id 映射为 SPEAKER_XX

合并相邻段：gap < merge_gap_s 则 merge

最小 turn：短于 min_turn_s 的段丢弃或并入邻居（策略可配置）

输出格式：

JSON（segments + speaker）

RTTM（可选）

验收

输出 speaker 段连续且不高频抖动

提供一个 demo CLI：输入 wav → 输出 RTTM/JSON

6. 工程要求（对 Codex 的具体指令）
6.1 代码结构建议

src/audio/preprocess.rs：读取、归一化、重采样

src/segmentation/onnx.rs：ORT session + IO shape 解析

src/segmentation/sliding.rs：窗口生成、overlap-add 融合

src/postprocess/binarize.rs：阈值/滞回/填洞/去毛刺

src/embedding/onnx.rs：embedding session

src/clustering/ahc.rs：AHC + 距离矩阵

src/pipeline.rs：把上述串起来

6.2 配置参数（统一放到 struct）

提供一个 DiarizationConfig：

audio: target_sr=16000

segmentation:

duration_s, step_s

window_weight: hann|triangular|uniform

threshold_on/off

min_duration_on/off

embedding:

exclude_overlap: bool（默认 true，参考 community-1）

clustering:

method: ahc

threshold / num_speakers

linkage: average|complete

smoothing:

merge_gap_s

min_turn_s

6.3 依赖建议（crate）

ndarray（已用）

ort（已用）

rubato（重采样）

rayon（窗口并行推理）

kodama（AHC）

serde + serde_json（输出）

thiserror / anyhow（错误处理）

clap（CLI）

7. 测试与评估
7.1 单元测试（必须）

归一化边界测试

后处理（填洞/去毛刺）逻辑测试

overlap-add 对齐测试（构造一个窗口输出恒定值，融合后仍恒定）

7.2 集成测试（建议）

用一个小 wav（可放 tests/assets）跑全 pipeline，断言：

输出非空

speaker 数量在合理范围（比如 ≤ max_speakers）

段不重叠或按预期允许重叠

7.3 Debug/可观测性（强烈建议）

增加 --debug-dump：

segmentation global_scores 统计

每个 track 段数量/总时长

embedding 数量

聚类簇数

增加 --plot 可选（输出 csv 让外部画）

8. 里程碑拆分（让 Codex 分 PR 做）

PR-1（P0-1 + P0-2）

归一化 + 重采样

单测

PR-2（P0-3）

滑窗 + overlap-add（先 uniform 权重，再加 hann）

基础 debug dump

PR-3（P0-4 + P0-5）

多轨道解析 + binarize + 后处理

track 段输出

PR-4（P1-6 + P1-7 + P1-8）

embedding instance + exclude_overlap

AHC 聚类（kodama）

speaker 重建与输出格式

9. 需要 Codex 先做的“探测任务”（非常关键）

因为 segmentation ONNX 的输出 shape 在不同导出方式下可能不同，要求 Codex 先加一个工具函数：

fn inspect_onnx_io(session) -> (input_names, input_shapes, output_names, output_shapes)
并在首次运行时打印出来，写入 debug 日志。

并根据输出 shape 自动选择维度排列，统一到 [frames, tracks]。