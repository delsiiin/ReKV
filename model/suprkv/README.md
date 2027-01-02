# suprKV：摘要引导的渐进式 KV 缓存压缩

Python 包为 `model.suprkv`，数据集评测入口为 `video_qa.run_eval --method suprkv`。`video_qa.suprkv_stream_vqa` 中的 `SuPrKVStreamVQA` 与原 `ReKVStreamVQA` 一样继承 `BaseVQA`，复用 `work()` 加载数据和模型、`analyze()` 遍历视频和保存 CSV。`video_qa.run_eval` 中的 `eval_rvs_ego` 和 `eval_rvs_movie` 分别实现各自的启动、合并和评分流程，并按 `--method` 选择 ReKV 或 SuPr-KV；测试与性能基准文件统一使用 `suprkv` 命名。

采用 ReKV 单进程顺序执行方式的压缩后端（默认 GPU 常驻，可选 CPU 卸载；默认单模型，可选独立摘要模型），支持 `video_qa/model_paths.py` 的 `MODEL_PATHS` 中全部模型：LLaVA-OneVision、Video-LLaVA 和 Qwen2.5-VL。所有方法共用这一模型列表。每个 worker 顺序处理视频和问题；数据集评测可以按 GPU 分片。原有 ReKV 评测命令不变。

Video-LLaVA 通过 `--model video_llava_7b` 选择，复用现有的视觉特征和对话格式。
原 checkpoint 每帧为 257 个 token；运行时根据视觉配置确定实际帧大小。
支持 `summary` / `frame_mean_query` 评分和 `layer` / `head` 压缩。
直接使用 Python 时，设置 `model_family='video_llava'`，并传入相应 `model_path`。

Qwen2.5-VL 使用 `--model qwen2_5_vl_3b`、`qwen2_5_vl_7b` 或 `qwen2_5_vl_72b`；
`--model_path` 可覆盖为本地同类模型。Python 入口需设置
`StreamingConfig(model_path='Qwen/Qwen2.5-VL-7B-Instruct', model_family='qwen2_5_vl')`。
SuPr-KV 原生适配 Qwen2.5-VL：视觉编码直接调用 checkpoint 默认的 `Qwen2_5_VLProcessor`，保留原图宽高比与相邻 2 帧时间 patch 合并（`temporal_patch_size=2`，流式奇数尾帧在问答或段提交时自动单帧 pad，不前瞻未来帧），并为单个时间 patch 施加默认 `512` 视觉 token（`512 * (patch_size * spatial_merge_size)^2` 像素，约 `401,408` 像素）的分辨率上限，避免高分辨率视频（如 1080p/2.5K/4K）按 2 帧编码时未降采样撑爆保护区预算；CUDA 默认按 checkpoint 原生 `bfloat16` 加载；视频编码、缓存检索、问答与主模型摘要均使用原生 3D M-RoPE（按真实时间戳保留绝对 `t` 轴与 `(h, w)` 空间坐标，仅当超出 `max_position_embeddings` 时对检索帧的 `t` 轴做紧凑重排，同时保持空间坐标不变），并兼容 `summary`/`frame_mean_query`/`frame_info_nucleus`、`layer`/`head`、`info_bottleneck`、逐 KV head `budget_tokens` 检索、`offload` 以及 CUDA ragged/packed 加速路径。
独立摘要模型仍为 OneVision。完整语义与运行示例见 [主文档](../../README.md#qwen25-vl-with-all-inference-methods)。

## 逐帧编码与字节预算触发

编码使用当前设备驻留缓存的完整前缀，包括初始化提示词和所有保留帧的存活 token。
第一次达到预算前，逐帧编码并保留完整 KV；每帧编码完成后检查实际缓存字节。
达到或超过 `budget_bytes` 时立即提交待评分帧并执行压缩，不等待语义段或评分批次满。
之后用压缩后的缓存作为前缀继续逐帧编码，再次达到预算就再次压缩。
`recent_frames` 只控制原精度保护及检索配额，不再限制视频编码前缀。

```text
逐帧编码 → 追加完整帧 KV → 检查字节预算
                           ├─ 未达到：继续下一帧
                           └─ 已达到：提交评分 → 删除低分 token → 必要时降位/淘汰
                                                 ↓
                                     使用保留 KV 编码下一帧
```

分段与 `frame_score_batch_size` 仍控制常规评分提交；未达到预算时只评分、划分高低分区，
不删除 token 或量化。预算压力可以提前结束当前评分段/批次。
压缩策略保留原来的低分删除、高分降位、整帧淘汰顺序，sink 和 recent 帧仍受保护。
开启 CPU offload 后，移到 CPU 的帧只参与问答检索，不再作为视频编码前缀。

每层每帧的反量化结果可在后续帧之间复用。分类、降位、删除 token 或整帧卸载会使对应项失效，
检索命中数变化不会使其失效；reset 释放所有复用项。head 模式允许每个 KV head 具有不同前缀长度。
前缀通过弱引用订阅帧表变更，将同一帧的多次更新合并为一次失效检查；普通帧不再扫描全部物化项。
替换帧表时重新绑定并校验，reset 解除订阅。CUDA 下将缺失/失效的帧×层一起反量化，
通过高低分区有序索引的归并位置恢复原 token 顺序，避免逐 head 的反量化、拼接和排序启动。
编码保留原始连续视频位置：删除历史 token 后不重编号或再次旋转已存储 K；
新帧位置在 `max_position_embeddings` 以内为 `sink_tokens + frame_id * frame_tokens`，避免不同 head 的保留长度改变位置。
当 1D RoPE 长视频（如 OneVision 超过 32k 或 Video-LLaVA 超过 4k）在编码阶段逼近 `max_position_embeddings` 时，
仅在 `EncodingPrefix` 的反量化编码视图上按帧槽或逐 head 存活 token 做一次性的位置差紧凑回卷（右对齐至当前编码游标），
同时新帧写入持久缓存的 K 仍保留单调绝对位置 `rope_start = sink_tokens + frame_id * frame_tokens`，
不改写已量化持久载荷，与 QA 检索重定位、pre-RoPE 代表向量及 CPU 卸载完全解耦。
编码前缀使用 `EncodingKV(key, value)`，直接读取已完成 RoPE 的历史 K，
不再逐帧、逐层、逐 head 构造历史位置张量。检索重定位仍保留源位置元数据。

反量化复用项是额外工作内存，以 `encoding_prefix_working_bytes` 单独报告，不计入压缩载荷预算。
实际前向还需要拼接前缀及 attention 临时张量，因此 `budget_bytes` 不代表 GPU 峰值显存上限。
该流程适用于 OneVision、Qwen2.5-VL 和 Video-LLaVA 的共享引擎。

CUDA FP16/BF16 的 head 级编码使用批量变长 attention：前缀仅提供有序帧片段，
一个 kernel 在使用该层时将各片段和当前帧按实际长度紧凑整理，另一个 kernel 同时处理全部 Q head。
每个 GQA 分组读取自己的 KV 区间，当前帧使用 `历史长度 + 帧内位置` 作为因果边界，
不填充到最长 head。Q/K 在进入该路径前已按原始视频位置完成 RoPE，kernel 不重定位。
该路径复用 ReKV 的 online-softmax 内循环，不新增跨帧常驻缓冲区。
CPU、FP32、非单样本、非支持 head_dim（16/32/64/128）或关闭 flash attention 时，
继续使用逐 head 路径。检索/生成的变长缓存有独立的 RoPE 重定位逻辑。

前缀优化的真实视频配对评估使用 `tests/benchmark_suprkv_prefix_optimization.py`。
修改前保存 `encoding.py`，通过 `--reference-source` 加载；同一个模型交替执行前后版本，
逐帧比较 decoder 输出、最终缓存载荷，并在首轮比较全部问题的答案和检索帧。
输入从 observation 结果中记录的原视频及源帧索引恢复，计时排除视频解码、模型加载、问答和一致性校验。

```bash
python tests/benchmark_suprkv_prefix_optimization.py \
  --source-result results/rvs_observation/1494ceefbb799c5c9da10bd0/result.json \
  --reference-source results/diagnostics/suprkv-prefix-optimization-20261112/reference_encoding.py \
  --output /tmp/suprkv-prefix-evaluation --rounds 3
```

2026-11-12，RTX PRO 5000 72GB、OneVision 7B BF16、150 帧、8192-token 字节预算、
`recent_frames=2`、head 分区、`frame_mean_query`、评分批次 8，三轮中位数：
编码总耗时 28.37 → 19.54 秒（减少 31.1%），其中前缀构造 15.37 → 6.61 秒（减少 57.0%）。
六次运行的逐帧输出和最终缓存逐位一致，首轮前后版本的 9 个问题答案及检索帧一致。
计时包含同步分阶段 profiler 开销；这是单视频编码评估，不代表完整问答耗时或数据集准确率。

比较 head 级编码的逐 head 与批量路径，可运行：

```bash
python tests/benchmark_suprkv_prefix_optimization.py --compare-headwise-attention \
  --source-result results/rvs_observation/1494ceefbb799c5c9da10bd0/result.json \
  --output /tmp/suprkv-head-batched-evaluation --rounds 3
python tests/benchmark_suprkv_encoding_attention.py --output /tmp/suprkv-head-batched-attention.json
```

2026-11-12，同上 RTX PRO 5000 72GB / OneVision 7B BF16 的 150 帧配置，三轮中位数：

| 指标 | 逐 head | 批量变长 |
| --- | ---: | ---: |
| 编码总耗时 | 19.56 秒 | 17.73 秒 |
| LLM 前向（包含 attention 的 K/V 准备） | 7.70 秒 | 5.94 秒 |
| 编码峰值 allocated 显存（含模型） | 22.71 GiB | 22.76 GiB |
| 最终前缀工作内存 | 0.80 GiB | 0.80 GiB |

编码总耗时减少 9.3%，LLM 前向减少 22.8%。六次运行的逐帧输出、最终缓存均逐位一致，
首轮 9 个问题的答案与检索帧一致。显存峰值包含本配对脚本的一致性检查临时分配，
不与其他脚本或先前轮次的绝对值直接比较。该结果仅覆盖这段视频的编码过程。

独立 attention 微基准（同一 GPU、BF16、28 个 Q head / 4 个 KV head、196 个 query、
head_dim=128，预热后交替运行 30 次，包含紧凑拼接与同步）：
四个前缀均为 4096 token 时，0.466 → 0.217 ms（2.15×）；
前缀分别为 2048/4096/8192/16384 token 时，0.765 → 0.512 ms（1.50×）。
两组输出与逐 head 路径逐位一致；微基准加速比不能直接作为完整编码加速比。

后续批量量化、失效更新和分片前缀整理的配对评估（相同视频和配置，三轮中位数）：

| 指标 | 上述 head 批量 attention 基线 | 批量缓存处理 |
| --- | ---: | ---: |
| 编码总耗时 | 18.17 秒 | 13.73 秒 |
| 前缀准备 | 6.81 秒 | 2.42 秒 |
| 量化/降位阶段 | 1.89 秒 | 1.18 秒 |
| LLM 前向（包含当前层前缀整理） | 5.94 秒 | 6.68 秒 |
| 编码峰值 allocated 显存（含模型） | 17.05 GiB | 16.44 GiB |
| 最终前缀工作内存 | 0.80 GiB | 0.80 GiB |

编码总耗时减少 24.4%。前缀整理移入当前层 attention，使 LLM 阶段的计时有所增加，
同时减少编码前预先拼接全部层前缀的临时显存。六次运行的逐帧输出、最终缓存、
逐帧受管理字节和压缩触发次数均一致；首轮 9 个问题的答案与检索帧一致。
结果保存在 `results/diagnostics/suprkv-batch-pipeline-20261112/evaluation/report.json`。

```bash
python tests/benchmark_suprkv_prefix_optimization.py \
  --source-result results/rvs_observation/1494ceefbb799c5c9da10bd0/result.json \
  --reference-source results/diagnostics/suprkv-batch-pipeline-20261112/reference_encoding.py \
  --reference-cache-source results/diagnostics/suprkv-batch-pipeline-20261112/reference_cache.py \
  --output /tmp/suprkv-batch-pipeline-evaluation --rounds 3
```

## Token 评分策略

压缩粒度通过 `--compression-granularity {layer,head}`（或 `--compression_granularity`）选择，与评分 Query 来源独立：

- `head`（默认）：每个 KV head 按自己的帧内准则独立分类，使用连续 payload 和 offsets 存储各自保留的 token；配合默认 `rate_policy=info_bottleneck` 按逐 head 信息瓶颈下凸包调度降位与淘汰。
- `layer`：原流程，跨 KV head 平均分数，每层每帧共用高低分 token 索引与矩形 KV；未显式指定 `--rate-policy` 时 CLI 自动回退 `legacy`。

```bash
# 默认模式（frame_info_nucleus + frame + info_bottleneck + qa_decay=0.9 + head）
bash run_suprkv.sh
# 切换回原层级共享流程
bash run_suprkv.sh --compression-granularity layer --scoring-strategy summary --scoring-scope segment --rate-policy legacy
```

Python `StreamingConfig()` 默认使用 `scoring_strategy='frame_info_nucleus'`、`scoring_scope='frame'`、`rate_policy='info_bottleneck'`、`qa_decay=0.9`、`compression_granularity='head'`。观察页“Token 删除粒度”提供相同开关。`head` 模式在原预算结果目录下增加 `compression_head/`，其后继续追加 `rate_info_bottleneck/`、评分策略或摘要模型子目录；`layer` 保持原目录。两种模式均写入运行配置和缓存统计。

默认 `StreamingConfig(scoring_strategy='frame_info_nucleus')` 使用无参数 Value-Innovation 信息核评分（跳过摘要）；可通过 `--scoring-strategy summary` 切换回摘要评分流程，或通过
`--scoring-strategy frame_mean_query`（也支持 `--scoring_strategy`）切换到帧均值 Query：

```bash
python -m video_qa.run_eval --method suprkv --dataset rvs_ego --scoring-strategy frame_mean_query
```

流式编码时，每层将每帧图片 token 的 RoPE 前 Q 沿 token 维以 FP32 求均值，保留 heads。
`--scoring-scope {segment,frame}`（别名 `--scoring_scope`）选择评分范围，在 `frame_info_nucleus` / `frame_mean_query` 下默认 `frame`（`summary` 下默认 `segment`）。
`segment` 保留原流程：视觉 EMA 和最少/最大帧数确定边界，段内每个帧 Query 对整段 Key 评分，
再沿 Query 帧维平均；`head` 仅聚合同一 KV head 对应的 GQA Query heads，`layer` 聚合全部 heads。
设置 `--scoring-scope frame` 启用逐帧实现，支持 `frame_mean_query` 的 `layer` 和 `head` 两种粒度。
第 f 帧的平均 Query 只与第 f 帧的原始 RoPE 前 K
计算 `QKᵀ / √head_dim`。`head` 在点积后平均同一 KV head 对应的 GQA Query heads，得到 `[F, Hkv, N]` 分数；
`layer` 在点积后平均全部 heads，得到 `[F, N]` 分数，同一层的所有 KV heads 共享 token 分区。
不做 softmax，不施加因果 mask，也不聚合其他帧的 Query。逐帧模式不创建或运行视觉分段器，
`ema_alpha`、`min_segment_frames`、`max_segment_frames` 不参与处理时机选择。

逐帧模式默认每编码一帧立即评分、分区和检查预算。`--frame-score-batch-size N`（别名
`--frame_score_batch_size`）可累积 N 帧后统一处理；segment 模式忽略此参数：

```bash
# 原 segment 分段与评分（默认）
bash run_suprkv.sh --scoring_strategy frame_mean_query --compression-granularity head --scoring-scope segment
# head-level 逐帧评分，累积 4 帧提交
bash run_suprkv.sh --scoring_strategy frame_mean_query --compression-granularity head --scoring-scope frame --frame-score-batch-size 4
# layer-level 逐帧评分，累积 4 帧提交
bash run_suprkv.sh --scoring_strategy frame_mean_query --compression-granularity layer --scoring-scope frame --frame-score-batch-size 4
```

Python 使用 `StreamingConfig(scoring_strategy='frame_mean_query', compression_granularity='layer',
scoring_scope='frame', frame_score_batch_size=4)`。批量处理仍逐帧独立评分；N 只控制提交频率，不改变评分公式。视频编码仍逐帧进行。
N 越大，常规评分提交间隔越大，临时 Q/K 内存也可能增大；预算仍在每帧后检查，达到预算会提前提交。
不足 N 帧的尾批通过 `close_segment()` 提交，`StreamingRuntime.ask()` 会在问答快照前自动提交尾批。
提交事件为 `frame_batch_commit`，`scoring_scope="frame"`；兼容字段 `segment_id` 仅作为批次编号。

`frame_mean_query + layer` 在默认 `scoring_scope='segment'` 下保留原有分段评分：段结束后，每个帧 Query 与整段 Key 计算点积，
沿 Query 帧维及全部 head 维求均值，得到 `[F, N]` 分数。`summary` 也保留原分段流程。
实际分类使用 softmax 前分数：`layer` 以每层每帧的 token 均分为阈值，`head` 以每层每帧每个 KV head 自己的 token 均分为阈值；等于均分归为高分。
量化、预算、recent 保护和问答检索策略保持原有行为。

该策略不加载摘要模型、不生成摘要、不提取文字 Q，忽略 `summarizer_model_path`，
不检查该路径的 checkpoint。待处理帧仅保留临时帧 Query 均值和评分 Key，不保留摘要用视觉特征；
Query 均值计入工作内存，不进入持久 KV 预算或问答 snapshot，提交或重置后释放。
评分失败沿用当前批次或当前段全高分保留，OOM 和取消传播到调用方。

评测结果在原预算目录下追加 `scoring_frame_mean_query/`，不与默认 summary 策略混用。
逐帧 `head` 模式进一步追加 `per_frame/batch_N/`，隔离旧版分段评分及不同提交频率的结果。
普通观察页提供 softmax 前后热图，但其完整视频 prefill 与流式压缩上下文不同，分数可能不同。

## 整帧淘汰时的 CPU 卸载

`--offload`（别名 `--offload-enabled`、`--offload_enabled`）启用 CPU 存档，默认关闭；
`--no-offload` 可显式关闭。Python 配置为 `StreamingConfig(offload_enabled=True)`。

```bash
bash run_suprkv.sh --offload
# 可与 layer/head、segment/frame 及 packed attention 组合
bash run_suprkv.sh --offload --compression-granularity layer --scoring-scope frame
```

预算处理仍按“删除历史帧低分 token → 高分 KV 降一档 → LFU/FIFO 整帧淘汰”的顺序执行。
开启卸载后，最后一步将该帧**当时剩余的压缩 KV**保存到 CPU，释放设备侧持久记录。
压缩码、scale/offset、token 索引、head offsets、代表向量、时间戳及 RoPE 起点均保留；
此前已删除的低分 token 不会恢复。sink、recent 帧仍受保护，不参与卸载。

沿用 ReKV 的 CPU 保存、检索后回载方式：CUDA 模式下 CPU 载荷使用 pinned memory。
问答快照同时包含常驻帧和 CPU 帧，先用代表向量排名，再仅将命中帧的当前层 KV 搬到设备，
交给现有 dense/headwise/ragged/packed 检索路径处理。回载只服务当前问答，不将帧重新放入设备侧持久缓存。
CPU 帧同样累计检索命中次数；reset 或关闭运行时会随缓存释放存档。

`budget_tokens` 继续约束设备侧持久缓存，CPU 存档独立计量，目前没有 CPU 容量上限。
`offloaded_bytes` 包含 CPU 存档元数据，`offloaded_tensor_bytes` 仅计其张量存储；
`resident_frames` 与 `offloaded_frames` 分别记录两级帧数，`retained_frames` 为两者之和。
`counts.evicted_frames` 仅统计永久删除，`counts.offloaded_frames` / `last_event.offloaded` 记录卸载。
结果目录增加 `offload_cpu/`，观察页面提供同名开关并显示 CPU 占用及 `offloaded` 帧状态。

## 独立摘要模型

默认由主模型生成 segment summary。通过参数启用独立 OneVision：

```bash
bash run_suprkv.sh \
  --summarizer-model-path llava-hf/llava-onevision-qwen2-0.5b-ov-hf
```

Python 使用 `StreamingConfig(summarizer_model_path="llava-hf/llava-onevision-qwen2-0.5b-ov-hf")`。
参数接受 Hugging Face ID 或本地 OneVision 目录；`None` 使用主模型。两模型同进程、同设备、同浮点精度，
各自使用视觉编码器、projector 和 tokenizer，不共享投影特征。小模型仅生成文本，主模型重新分词并提取
各层 RoPE 前 Query；摘要提示词、生成上限及 KV 评分策略沿用原实现。

两个模型的上下文上限都参与闭段判断。开放段保留两套视觉特征，供小模型失败时主模型重试一次。
空摘要或可恢复的视觉/生成错误触发重试；重试失败时全段按高分处理并执行原有预算策略。
加载失败、CUDA OOM 和取消直接传播。未启用压缩时不加载独立模型。

默认结果目录不变；独立模型追加 `summarizer_<模型名>-<完整路径字符串 SHA-256 前8位>` 子目录。
启用小模型会增加常驻权重和段特征占用；显存、速度和问答质量需分别测量。

## 运行

### 数据集评测

在 `rekv` 环境、项目根目录执行 `bash run_suprkv.sh`，按脚本配置运行 RVS-Ego。下面的命令通过 `--max_samples 0` 遍历全部视频及问题：

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0

python -m video_qa.run_eval \
  --method suprkv \
  --model llava_ov_7b \
  --dataset rvs_ego \
  --num_chunks 1 \
  --max_samples 0 \
  --sample_fps 0.5 \
  --retrieve_size 64 \
  --budget_tokens 4096 \
  --max_segment_frames 32
```

`--model`、`--dataset`、`--num_chunks`、`--max_samples`、`--sample_fps`、`--retrieve_size`、`--debug` 和 `--only_eval` 复用 ReKV 的含义。`--max_samples 0` 表示标注文件中的全部视频；非零值在分片前全局截取，保留每个视频的全部问题。`--debug true` 则仅处理每个分片的首个视频。

SuPr-KV 支持 `rvs_ego`、`rvs_movie` 两个流式开放问答数据集，使用 ReKV 相同的默认标注路径和评分脚本。按标注中的 `end_time` 顺序回答，累计编码采样数组 `video[:int(end_time * sample_fps)]`，每次只编码新增部分。CSV 字段与 ReKV 流式输出一致：`video_id`、`question`、`answer`、`pred_answer`、`retrieve_size`、`chunk_size`（固定为 1）。SuPr-KV 新增的运行配置与缓存统计单独保存在 `.stats.jsonl` 中。

离线数据集支持 `mlvu`、`qaego4d`、`egoschema`、`activitynet_qa` 和 `cgbench`，例如 `python -m video_qa.run_eval --method suprkv --dataset qaego4d --max_samples 5`。`SuPrKVOfflineVQA` 逐帧编码完整视频并结束最后一个片段，再复用该视频缓存回答全部问题，无需 `end_time`。开放题沿用 ReKV 的输出字段；选择题另存 `choices`、`correct_choice`、`pred_choice`、`qa_acc`（百分数），`question_type` 映射为 `task`。无公开答案时沿用 ReKV 取首个选项的约定，此时 `qa_acc` 不能视为真实准确率。离线开放题直接复用 `ReKVOfflineVQA.video_open_qa`，选择题复用 `BaseVQA.format_mcqa_prompt` 和 ReKV 的 OneVision 对话模板：检索仅输入原始问题；选择题生成 prompt 包含选项，并以 `Best option: (` 开始回答。开放题默认生成 1024 个新 token、选择题生成 16 个，覆盖 runtime 的 `--max_new_tokens`。两者均使用贪心生成和 EOS 停止，解码清理及非空答案的选项解析与 ReKV 一致；SuPr-KV 保留空选择题答案记错的处理。只生成离线预测可运行 `python -m video_qa.suprkv_offline_vqa --anno_path data/qaego4d/test_mc.json --save_dir results/suprkv_offline`。

每个 worker 的主模型及可选摘要模型均只加载一次，在视频之间调用 `reset()` 复用权重。`--num_chunks` 是 worker 数量，每个 worker 使用一张 GPU，沿用原 ReKV 的编号方式，由 worker 索引分配 GPU（第 0 个 worker 使用 GPU 0，以此类推）。SuPr-KV 目前不支持单模型跨 GPU 切分，72B 模型也必须能放入单张设备。`--model_path` 可覆盖 `--model` 对应的同架构 checkpoint。

`--n_local` 是 ReKV 的局部注意力窗口，不能作为 SuPr-KV 预算使用；SuPr-KV 模式会明确拒绝该参数。使用 `--budget_tokens` 设置压缩缓存预算、`--recent_frames` 设置保护的最近帧数。SuPr-KV 扩展参数同时接受下划线和连字符写法。

默认结果目录为 `results/suprkv/<model>/<dataset>/<retrieve_size>-<sample_fps>/budget_<budget_tokens>/`，限量运行追加 `samples_<max_samples>/`。运行时每道题完成后更新 `results.csv`，并在同一目录保存断点 `progress.sqlite3`。中断后使用原参数加 `--resume` 继续。所有分片完成后按标注顺序输出答案和各分片的逐视频统计 `.stats.jsonl`，再调用评分脚本。直接调用 worker 时，与 ReKV 一样通过必填的 `--anno_path` 和 `--save_dir` 指定标注文件和结果目录；数据集名称仅由 `run_eval` 使用。

`run_eval` 的开放式问答评分沿用原项目的 GPT 评分配置，生成答案后自动评分；用相同参数加 `--only_eval` 可对已有结果单独评分。从头启动预测时会清理该结果目录下旧的评分缓存 `tmp/`。使用 `--resume` 会保留当前运行已完成的评分。

只生成流式预测、不合并或评分时，直接调用 worker：

```bash
python -m video_qa.suprkv_stream_vqa \
  --anno_path data/rvs/ego/ego4d_oe.json \
  --save_dir results/suprkv_stream \
  --sample_fps 0.5 \
  --budget_tokens 8192
```

`add_suprkv_arguments()` 逐项声明方法参数并提供作用说明，可用 `python -m video_qa.suprkv_stream_vqa --help` 查看。默认缓存预算为 8192 个 FP16 等效 token；流式问答和片段摘要默认分别最多生成 256 个新 token，离线问答使用上述 ReKV 的 1024/16 上限。

默认从 Hugging Face 加载 `llava-hf/llava-onevision-qwen2-7b-ov-hf`，首次使用自动下载并缓存。
可用 `--model_path` 指定同架构模型 ID 或本地目录，用 `HF_HOME` 指定模型缓存目录。ReKV 与 SuPr-KV 共用 `video_qa/sampling.py`，采用原 ReKV 的采样规则：NPY 视为每秒一帧，使用 `np.linspace(0, 总帧数 - 1, int(总帧数 × sample_fps), dtype=int)`；MP4 使用 `int(round(原视频平均FPS) / sample_fps)` 的固定整数步长。这与 observation 在开始时间过滤、帧数限制之前的正常采样结果一致。MP4 时间戳仍由帧索引除以未取整的平均 FPS 估算，并非逐帧容器时间戳。两种方法的 RVS 问答均恢复原 ReKV 的 `int(end_time * sample_fps)` 数组切片边界，右边界不包含在内，超出视频长度时自然截断。ReKV 按问题批量编码新增帧，SuPr-KV 逐帧编码；重复边界不重复编码。SuPr-KV 回答时使用已编码帧的缓存快照，不再按标注时间做第二次过滤，因为数组切片选中的源帧时间可能等于或超过 `end_time`。

### 与 ReKV 的代码对应

- `video_qa/base.py`：共用参数、数据分片、模型加载入口、视频遍历和 CSV 保存。
- `video_qa/suprkv_stream_vqa.py`：与 `rekv_stream_vqa.py` 对应，只实现流式编码和问答；另存方法配置与缓存统计。
- `video_qa/suprkv_offline_vqa.py`：复用 ReKV 的开放题方法和选择题 prompt 构造，逐次设置离线回答上限，使用 SuPr-KV 完整视频编码与统计输出。
- `model/suprkv`：KV 保留在 GPU，负责分段摘要、重要性评分、压缩和检索；问答脚本不处理量化或缓存内部状态。

### Worker 运行时接口

模型在 worker 进程中加载一次，视频编码、段总结和问答使用同一个对象顺序调用。每个问题都回答完毕后再编码后续帧。worker 内没有额外的推理子进程、IPC 队列或异步解码调度；默认使用分配给该 worker 的 GPU，其逻辑编号为 `cuda:0`。

```python
from model.suprkv.runtime import StreamingConfig, StreamingRuntime

if __name__ == '__main__':
    config = StreamingConfig(device='cuda:0', budget_tokens=4096)
    with StreamingRuntime(config) as stream:
        stream.append_frame(rgb_frame_0, timestamp=0.0)
        answer = stream.ask('What is happening?', cutoff=0.0)  # 同步完成回答
        stream.append_frame(rgb_frame_1, timestamp=1.0)  # 回答后再继续编码
        stream.close_segment()  # 视频结束时提交末段
        stats = stream.memory_stats()
```

帧和问题必须按事件时间提交；不支持在已经编码未来帧后查询历史快照。`reset()` 仅清空视频状态，不重新加载模型。模型执行异常会释放问题快照并关闭当前 runtime；`close()` 释放该 runtime 持有的模型引用。接口面向单线程顺序调用。

`get_prompt(query, mc=False)` 和 `question_answering(input_text, max_new_tokens=128)` 提供 ReKV 问答接口适配：`input_text["question"]` 仅用于检索，`input_text["prompt"]` 原样用于生成。`ask(question, prompt=..., max_new_tokens=...)` 也支持同样的逐次调用配置，不修改 runtime 的默认值；省略这些参数保持原流式行为。离线参数只影响该次问答的生成 prompt、token 上限和 QA 注意力窗口，不修改编码窗口、摘要、分段或压缩流程；后续流式问答仍使用原配置。外部指定 `retrieved_indices` 尚不支持，传入非空值会明确报错。

## 算法

- 分段复用 observation 的投影/池化前视觉特征距离、历史 EMA 阈值、首对帧 warmup；运行配置默认 `alpha=.2`、`min_segment_frames=4`。达到 `max_segment_frames=32` 或 summary 上下文容量上限时闭段，不重置 EMA。
- summary 使用 observation 代码中的提示词，在独立原生上下文生成；重新分词并提取纯文本 prefill 的 RoPE 前 Q。每层按原生 GQA 映射求 summary Q 与暂存的 **RoPE 前 K** 的点积均值，不做 softmax，不跨层平均。默认 `layer` 聚合摘要 token 和全部 heads，以该层帧内均分划分共享高低分区；`head` 只聚合摘要 token 和同组 Q heads，以每个 KV head 自己的帧内均分独立分类。大于或等于均分归为高分，其余归为低分。分区掩码作用于 **RoPE 后 K 和原始 V**，K/V 成对删留；V 不应用 RoPE。summary 为空/计算失败时全帧按高分保留并记录原因。
- 持久缓存、量化载荷和问题快照中的 K 均为编码时局部 attention 使用的 RoPE 后 K。RoPE 前 K 仅作为分区评分工作内存，段提交成功或评分失败后均释放；不进入快照。未启用压缩的基线也存储 RoPE 后 K，但不保留评分副本。
- sink 为初始化提示词；最新两帧是 recent，始终使用原始模型精度。未闭合段全精度暂存并可检索。各层的标签在段提交时固定。
- 每帧后达到字节预算会立即提交当前段/批次；常规评分提交后也检查预算。达到预算时：先丢弃所有已闭合非保护帧的低分区；若仍超预算，则基于边际失真/字节比 $\text{Cost}(s, b \to b') = E_s I(s)\,\Delta\mathcal{E}(s, b \to b') / \Delta B_{\text{eff}}(s, b \to b')$ 将各候选槽位的降位动作（`16→8`、`8→4`、`4→2`）与 `2-bit` 冷槽位淘汰动作（`2→0`，软 LFU 直接按 `Cost` 竞争，平局按 FIFO）纳入统一调度，按预算缺口增量推进直至低于预算——在 `head` 粒度（未开启 offload）下，上述评估、降位与淘汰全链路统一到 `(帧, 层, KV head)` 粒度，由向量化状态表按各 `(层, head)` 独立的相邻帧新颖度、16-bit 原始张量按 `group_size` 分组计算的精确量化敏感度 `r8`（跨 `16→8→4→2` 保留，不再用打包参数覆盖导致离群值敏感度坍缩）、按问题指数衰减（`qa_decay=0.9`）的竞争分母问答概率 `qa_prob` 与选择性检索命中热度 `hit_score` 以及时间近因独立调度，同一 `(帧, 层)` 内不同 head 可并存不同位宽（`16/8/4/2/0-bit`），并支持 `plan_batch` 单次直接执行 `16→8/4/2` 降位；在 `layer` 粒度（无 offload）下同样采用问答衰减与软 LFU 按帧粒度调度；开启 CPU `offload` 时保持纯 LFU+FIFO 卸载。从而在长视频稳态下自组织维持混合精度金字塔，避免全缓存同步降位引发的瞬时 `2-bit` 精度坍缩与早期帧长期占坑。
- 每次问答在叠加新信号前先将已有槽位的调度 `qa_prob` 与 `hit_score` 乘以衰减系数 `qa_decay`（默认 `0.9`）；其中 `hit_score` 仅在该 `(层, head)` 的检索真正淘汰了至少 1 个候选历史帧（`0 < selected < alive`）时递增 `+1.0`，避免缓存未满或 `qa_budget` 过大时的全选噪声。`Frame.hits` / `Frame.head_hits` 保留精确整数累计次数供统计日志与 CPU offload 使用；一个问题在任一层用到某帧，该帧只加一次命中，recent 同样计数；summary 不增加命中。采用单调问题 ID 去重，不积累无限增长的历史 ID 集合。
- 分组方向参考 KIVI：**K per-channel**，固定 head 和 channel，沿 token 维分组；**V per-token**，固定 head 和 token，沿 channel 维分组。默认 group size=128。首次压缩先生成 16bit 整数编码，再降到 8bit；后续逐次降为 4/2bit。初始化、整数降位和打包仍采用 PM-KVQ 的公式、int16 容器和高位优先顺序。不使用 outlier calibration；sink、recent 始终保留原始模型精度，高分区在预算不足时渐进降位。

### 量化计算

默认 `layer` 保留原有 `[Hkv, N, D]` 矩形 KV 和共享索引。以下紧凑布局适用于 `head` 模式。

`head` 模式已经分类的高/低分区分别采用紧凑存储：`indices=[sum_h N_h]`、未量化 `K/V=[sum_h N_h, D]`，按 head 顺序拼接，用 `high_offsets/low_offsets` 定位各 head。offsets 是不可变的主机整数元组，读取时无需从 GPU 同步长度；KV 与位置索引保留在原设备。未分类帧和评分失败帧保留原有矩形布局。

仅量化高分 K/V，每层、每帧、每个 head 独立分组，`G=group_size` 必须为 8 的正整数倍。`CompactPackedKV` 将各 head 的 code、scale、offset 分别拼成连续缓冲区（必要时附带未降位 `16-bit` head 的紧凑切片与逐 head `head_bits` 记录）；不填充到最长 head，仅保留量化打包所需的尾部对齐。在 `head` 模式下各 `(层, head)` 独立决定位宽与淘汰时机。下表给出单个 head 的逻辑布局：

| 缓存 | 分组范围 | scale/offset 形状 | 内部打包方向 |
| --- | --- | --- | --- |
| K（`axis='channel'`） | 每个 channel 内的 G 个存活 token | `[D, ceil(N_h/G)]` | 转为 `[D, N_h]` 后沿 token 维打包 |
| V（`axis='token'`） | 每个 token 内的 G 个 channel | `[N_h, ceil(D/G)]` | 沿 channel 维打包 |

K 的分组按高分 token 的原始顺序进行，不跨 head、帧或层拼组；组内 token 共享该 channel 的量化参数。每个 head 反量化后恢复为 `[1, N_h, D]`，保持原始 token 顺序。较短 head 的 K 尾组会增加每个有效 token 分摊的参数与填充开销，预算账本按实际 storage 字节计量。

这里的 K 是 RoPE 后 K。每帧记录编码时的旋转起点 `rope_start`，存活 token 的源位置为 `rope_start + 原始帧内索引`。问答检索阶段（1D RoPE 与 3D M-RoPE 统一）未超 `max_position_embeddings` 时直接保留编码期原始绝对位置与跨 head 统一 `qa_rope_base`（免去重旋转计算，保持跨 head 相位一致、帧内空间间距与帧间真实时间跨度）；超窗时，1D RoPE 按各 head 自身选中序列（共享检索回退时按共享序列）排入无交叠的完整帧槽位（避免跨 head 并集误触发超窗，并保持 recent 帧距问题相对距离跨 head 一致且按各 head 选中帧规模对齐），若极短窗口（如 4k）下连单 head 完整帧槽位也无法容纳，则退回严格单调递增的存活 token 紧凑重排，绝不产生帧间位置交叠或时间倒置。量化发生在源位置旋转之后，位置差旋转不会重新量化或改写持久缓存。

底层 `StreamingKVCache.append_frame(timestamp, layers, score_keys=..., rope_start=...)` 的 `layers` 接收 RoPE 后 K/V，`score_keys` 接收逐层 RoPE 前 K；缺少评分 K 时分区会明确记录错误并按全高分保留，不会误用 RoPE 后 K 评分。完整前缀编码使用 `EncodingKV(key, value)`，兼容滑窗路径使用 `RotaryCache(key, value, positions)`；`head` 模式的逐 head 检索与解码使用 `HeadwiseRotaryCache(heads)`，每个 head 持有独立的长度和位置，各自映射到原生 GQA 的 Q head 组。CPU/普通路径按 head 读取，CUDA packed 路径复用单组融合 kernel；滑窗溢出时每个 head 独立切换到原有 dense 路径。两种路径均不填充到最长 head。

`retrieve_layer(..., headwise=True)` 返回 `(HeadwiseRotaryCache, frame_ids)`。矩形兼容接口只适用于总长度相同的 heads；源索引不同但长度相同时，位置数组为 `[Hkv, N]`。`LayerFrame.materialize_head(h)` 可读取单个 head；`materialize()` 只允许等长 heads，recent 帧因保留完整高低分区仍可使用此接口。

### 逐 KV head 独立预算检索

问答检索预算与压缩存储预算 `budget_tokens` 解耦：默认按 `sink_tokens + retrieve_size * frame_tokens` 计算单次问答的逐 head token 检索上限（从而 `--retrieve_size` / `topk` 真实生效），亦可通过 `--qa_budget_tokens` / `StreamingConfig(qa_budget_tokens=...)` 显式覆盖（设置时结果目录追加 `qa_budget_<N>/`）。

每层在等距候选位置（1D RoPE 为 `-ceil(N/2)`，3D M-RoPE 为 `t = qa_pos - 1`）上，每个 KV head 独立计算其 GQA group 内所有 Q head 与问题 token 对各历史帧代表向量的缩放点积均值（`head_history_scores`，除以 `sqrt(head_dim)`）；已在某 `(层, head)` 淘汰为空（0 存活 token）的帧在该 head 上遮蔽为 `-inf`，并以包含历史帧（含 `log(count)` 长度偏置）、recent 帧、sink 与因果 `question_key` 的完整竞争分母计算 softmax 概率，在每次问答时按 `qa_decay` 衰减旧值后回写 `_HeadRateTable.qa_prob` / `_FrameRateStats.qa_prob`。随后每个 KV head 按当前层该 head 的**实际存活 token 数**独立扣减必选的 `sink` 与 `recent` token，得到可用历史预算 `hist_budget = max(0, qa_budget - sink_tokens - recent_tokens_h)`，沿分数降序（稳定排序）贪心纳入历史帧，遇到单帧超出剩余预算时跳过该帧继续尝试后续更小帧，保证每个 head 的总检索 token 数满足 `sink + recent + selected_hist <= qa_budget`。激活记录在 `Frame.hits` / `Frame.head_hits` 保留真实整数命中（`recent` 帧仅计入帧级 `Frame.hits`），同时仅当该 `(层, head)` 检索具有区分度（`0 < selected < alive`）时递增经 `qa_decay` 衰减的调度命中热度；在 `head` 粒度且未启用 offload 时，预算淘汰按软 LFU 统一以 `Cost` 独立丢弃各 `(层, KV head)` 的低价值帧并释放存储，当一帧所有层和 head 均被清空时彻底移除该帧。

每个 head 按时间顺序读取自己选中的帧，独立重定位 RoPE，供其 GQA 组回答和生成。问题的 `hit_frames` 记录各层各 head 的帧 ID 并集。

CUDA 检索在同一个 kernel 中对问题 Q 和历史帧代表 K 应用 FP32 RoPE。同一问题内，候选位置顺序和旋转频率相同的层复用正弦、余弦表，检索结束后释放。变长 KV 读取只遍历一次各 head 选中的帧，同时计算缓存长度和写入位置。

第一次超预算压缩的路径是 **原始模型精度 → 16bit 整数编码 → 8bit 整数编码**。INT16 是本次压缩的中间阶段，不作为新增预算事件；未触发降位的高分区仍为原始模型精度，可压缩帧的低分区在超预算事件中直接删除。每个组取 `m=min(x)`、`M=max(x)`：

```text
scale16 = clamp(max(M-m, 1e-5)/65535, max=1e5)
offset  = -m
q16     = clamp(round((x+offset)/scale16), 0, 65535)
```

随后使用 PM-KVQ 原始整数移位公式降位。16→8、8→4、4→2 的 scale 分别乘以 **257、17、5**；offset 不变。反量化为 `x_hat=q*scale-offset`，不保留原精度备份，不重新计算范围。整数编码虽为无符号数值，存储容器为 `torch.int16`，解包时通过掩码恢复无符号值。

预算事件中的 CUDA 量化按设备、输入 dtype 和 group size 批量执行当前缺口选中的候选帧×层的 K/V，
有限值检查合并为每设备一次回读；已有整数载荷按来源位宽批量降位，未选中的高重要度帧保持原对象引用与精度不变。
各载荷拥有独立 storage，避免淘汰某帧后仍因其他帧引用而保留整批量化内存。
批量结果成功后再逐帧发布到缓存账本；CPU、不支持的布局或 group size 使用原路径。

16bit 初始化、scale 截断、整数降位及打包布局与本地 PM-KVQ 对照验证；K 的分组方向改为 KIVI 的 per-channel，并在转置布局上验证逐级编码与反量化。适配 ReKV 时保留 FP32 参数计算/存储，读取时恢复模型 dtype；PM-KVQ 数值对照以其 **FP32 输入量化器**为参考，使用相同输出 dtype 比较反量化结果。没有接入 PM-KVQ 的 SmoothAttention 重参数化或预算分配，也没有改为 KIVI 的直接目标位宽量化或 residual 缓存策略。

本后端支持两个方向的尾组：只用有效元素计算 min/max，K 的 token 维和 V 的 channel 维分别补齐到 8 的倍数供 2bit 打包，填充值不参与量化范围。模型 head_dim=128、G=128 时 V 无需填充，K 是否填充由该层该帧的高分 token 数决定。


## 缓存与内存口径

`budget_bytes = budget_tokens × 4 × Σ(layer.kv_heads × layer.head_dim)`，包括 K/V 两份、每个 FP16 元素 2 字节。实际计量覆盖管理器中的持久 K/V、量化参数、填充、位置索引、代表向量与元数据；以唯一 tensor storage 的 `nbytes` 加 Python 对象 `sys.getsizeof` 计量，不把逻辑 token 数当成真实压缩存储。

该指标是**受管理缓存字节**，包含 GPU tensor storage 和少量 CPU Python 元数据，不是进程 RSS 或 CUDA allocator 的全部占用。所有设备驻留帧（包括未闭合段、非 recent 帧）的规范 KV 均计入预算。模型权重、summary/问答临时张量、编码反量化复用项、被问题固定的旧版本属于工作内存。RoPE 前评分 K 由缓存账本单独计入 `cache_working_bytes`，不计入持久预算，段提交后释放。每帧编码完成后检查预算，达到阈值立即评分和压缩，使返回时受管理缓存低于预算；当前帧前向及压缩处理过程中仍可暂时超过预算。启动时会保守检查 sink/recent 的最低容量。

预算和报告使用 `accounting.py` 的增量引用计数账本：帧新增、分类、降位、删除以及快照获取/释放时更新变化的对象与存储。Python 对象身份和底层 tensor storage 分别去重；张量 view、跨层共享对象和旧快照均不会重复计费。正常预算查询与 `memory_stats()` 不扫描全部帧或访问全部 tensor storage，开销不随保留帧数增长；新记录的登记成本在帧更新时支付。仅修改命中数或关闭标记时，复用原有层与张量的登记记录。

段提交复用缓存返回的统计结果；模型参数字节数只在引擎初始化时计算。开放帧、位宽分布和逐帧 token 数也在更新时维护。整帧淘汰后的预算判断只读取账本，不再对剩余缓存重新递归核算。账本仅保存对象 ID、字节数、引用关系和弱引用，不额外持有已淘汰张量；回调采用弱引用，丢弃缓存不需要等待循环垃圾回收来释放 GPU 张量。

`cache.audit_accounting()` 可显式运行原始递归统计，核验持久字节、tensor/CUDA 字节、快照工作内存和持久帧集合；它用于测试或低频诊断，不在正常预算路径调用。通过 `cache.frames[id] = replace(...)`、`del`、`pop` 等操作更新不可变记录会自动更新账本；整体替换 `cache.frames` 属于兼容路径，会重建账本。入库后张量的形状和 storage 应保持不变。持久映射按实际保留的容器容量计费，因此元数据字节可能与旧版每次新建临时 dict 的结果略有差异。账本与索引自身的 CPU 管理结构由进程 RSS 反映，不包含在受管理 KV 预算中。

正确性测试：`python -m unittest discover -s tests -p 'test_suprkv_accounting.py'`。可用下面的合成基准比较管理路径；`--baseline` 接受修改前保存的 `model/suprkv/cache.py`，省略时仅测当前实现。默认每帧 8 个 token、28 层，主要复现对象数量；`--replay` 额外计时逐帧入库、token 评分、每两帧提交及报告。测量不包含模型前向、summary 生成或量化，不能作为整模型加速比例。

```bash
python tests/benchmark_suprkv_accounting.py \
  --baseline /tmp/cache-before.py --frames 128 --repeats 5 --replay
```

本机 CPU 合成基准（128 帧、28 层，单项预热 2 次后取 5 次中位数；连续重放为单次测量）：

| 管理路径 | 修改前 | 增量统计 |
| --- | ---: | ---: |
| 单次预算查询 | 92.70 ms | 0.0047 ms |
| 单次内存统计 | 187.18 ms | 0.0064 ms |
| 一帧提交及统计，不触发压缩 | 577.57 ms | 0.105 ms |
| 128 帧连续入库、评分、64 次提交及报告 | 31.17 s | 1.48 s |

增量登记有写入成本：同次基准中单帧入库从 1.85 ms 增至 2.77 ms；连续重放仍减少约 95% 的总耗时。上述结果只度量合成管理路径，不含真实视频模型推理。

主缓存和问题快照都留在调用方进程中。默认关闭 offload，K/V、低位载荷、scale/offset、位置索引、代表向量、summary Query 和待总结视觉特征均保留在同一 GPU；开启后，整帧淘汰的剩余 KV 与检索元数据保存在 CPU，命中时按层回载。降位和删除通过替换不可变记录完成；问答完成逐层检索后立即记录激活并释放快照，答案继续使用其选出的临时 GPU KV。不创建跨进程模型或缓存副本。检索代表向量在 1D RoPE 路径（OneVision / Video-LLaVA）下按 RoPE 前 Key 求均值并在检索时统一置于标准帧中心相对位置 `-ceil(N/2)`（丢弃低分区域时在量化前将存活高分 Key 按精确源位置 `rope_start + high_indices` 逆旋转回 RoPE 前再逐 head 求均值，后续量化降位不再改写），消除 196 token 帧内高频相位抵消与剪枝后的上下空间位置偏斜；3D M-RoPE 路径（Qwen2.5-VL）因同帧共享恒定 `t` 轴且需保留空间 `(h, w)` 偏移，仍使用量化前 RoPE 后均值。recent 占用 `topk` 名额，最终按时间拼接每层存活 token，并通过位置差旋转对齐 ReKV 滑动窗口注意力。

输出字段：

| 字段 | 含义 |
| --- | --- |
| `commits[].before_bytes/after_bytes` | 段提交时压缩前后的持久缓存字节 |
| `memory.persistent_bytes` | 设备侧受预算约束的持久缓存占用，不含 CPU 存档 |
| `memory.cache_device / offload_enabled` | 主缓存设备 / 是否开启 CPU 卸载，默认 false |
| `memory.offloaded_bytes / offloaded_tensor_bytes` | CPU 存档总字节（含元数据）/ 张量字节 |
| `memory.resident_frames / offloaded_frames / retained_frames` | 设备常驻帧 / CPU 存档帧 / 两者合计 |
| `runtime.inference_pid / model_instances / execution_mode` | 当前调用方 PID / 模型实例数（默认 1，独立摘要模式 2）/ sequential |
| `memory.model_parameter_bytes` | 主模型及独立摘要模型参数的总字节数 |
| `memory.summarizer_parameter_bytes / summarizer_model_path` | 独立摘要模型权重字节 / 模型路径；默认 0 / null |
| `memory.summarizer_failures / summary_retries / summary_failures` | 本视频小模型失败段数 / 主模型重试次数 / 最终摘要或 Query 失败次数 |
| `memory.last_summary` | 最近提交的摘要、实际来源、原始错误及重试结果 |
| `memory.summarizer_vision_seconds` | 小模型视觉编码累计耗时，包含在 encode_seconds 中 |
| `memory.cache_working_bytes` | 评分暂存、旧快照等额外缓存占用（当前值） |
| `memory.encoding_prefix_working_bytes` | 编码前缀复用的物化/反量化张量，不含原 KV 的直接引用及当前前向临时拼接 |
| `memory.feature_working_bytes` | 待总结段的两套视觉语言特征总占用（默认只有主模型） |
| `gpu_peak_bytes` | 对应进程 PyTorch 分配显存峰值，包含模型权重 |
| `process_peak_rss_bytes` | 对应进程 RSS 高水位，包含模型加载 |
| `memory.bits` | 高分区各位宽的“层×帧”记录数（`layer.bits`；当存活帧的某一层全部 head 被淘汰时计入键 `0`） |
| `memory.head_bits` | 逐 `(帧, 层, KV head)` 的精确位宽分布（`16/8/4/2/0`，含已淘汰 head 计数） |
| `memory.counts` | 超预算事件、低分区删除帧次、整帧淘汰次数 |
| `summary_seconds/score_compress_seconds/encode_seconds` | 当前进程中编码相关累计耗时；编码时间不含闭段 summary |
| `answers[].qa_seconds` | 同步问题检索与完整答案生成耗时 |

观察页 `frame_states.counts` 为每层各 KV head 的平均 token 数，仍以原始每帧 token 数为分母；`head_counts[layer][head]` 提供逐 head 的 `[原精度, INT8, INT4, INT2]` 明细。`count_unit='mean_tokens_per_kv_head'` 和逐层 `kv_heads` 标明口径。预算使用实际字节，不使用平均 token 数。

分段/summary 的存在会增加编码延迟。此实现验证功能和预算约束，不预设答案质量提升或实时吞吐达标。主模型 OneVision 当前要求每帧 196 个语言模型 token；模型配置不匹配时明确报错。PM-KVQ 仅作为算法参考，不需要安装其旧版 Transformers Cache 类。

## 验证

### Head + frame_mean_query 的评分与分区融合

CUDA/Triton 上，`head + frame_mean_query` 自动使用 `scoring_kernels.py`，按 `scoring_scope` 选择段内交叉评分或逐帧独立评分：

- 逐帧模式按目标帧、KV head 和 token tile 计算本帧 Query/GQA head 的 FP32 点积，
  块内完成缩放与 GQA 组均值归约，只输出 `[F, Hkv, N]` 分数。
  不提前平均 Query，不写出完整 logits，也不创建整批 FP32 K 副本。
  Segment 模式保留原实现，逐帧 Query 与整段 Key 计算点积并平均 Query 帧维。
- 每层全部帧/head 批量执行阈值比较、稳定前缀和与计数，计数只回传一次。
  随后一个 scatter kernel 写出高低分 K/V 和原始索引，不调用逐帧 `nonzero`。
  各帧的高低分区仍分别拥有精确大小的独立存储，保留预算释放与快照语义。
- 评分中的输入/输出有限值检查合并进 kernel，错误标记每层读取一次；
  加上分区计数读取，正常提交每层有两次必要的设备结果回传。
  任意层评分失败仍整批按原始高分区提交，OOM 继续传播。

评分支持 FP16/BF16/FP32 KV、head dimension ≤ 256；批量分区支持每帧
1–4096 token 的连续原始 KV。CPU、不支持的 dtype/形状或需要梯度的输入
使用原 PyTorch 路径。`layer` 和 `summary` 保留原路径。
分块归约改变浮点加法顺序，分数按 FP32 误差容限验证，不承诺任意输入下逐位相同；
测试同时比较实际 token 分区，包括精确均值 ties 和均值两侧的邻近分数。

```bash
python -m unittest discover -s tests -p 'test_suprkv_scoring_fusion.py' -v
python tests/benchmark_suprkv_scoring.py --compare-reference
# 无 CUDA 时执行真实 Triton kernel 的 CPU 解释器，仅验证算术/寻址和集成逻辑：
TRITON_INTERPRET=1 python -m unittest discover -s tests -p 'test_suprkv_scoring_fusion.py' -v
```

评分基准默认测 `head + frame_mean_query`，`--compare-reference` 同时关闭两个
融合路径作为对照；可通过 `--compression-granularity`、`--scoring-strategy`
选择其他组合。它报告预热后的闭段时延与临时显存峰值，不包含模型编码、量化或冷编译。

### Compact 首次量化与帧 Query 均值融合

`CompactPackedKV.quantize()` 在 CUDA/Triton 上按各 head 的实际分组数统一调度，
一次 kernel 直接写出最终连续的 data、scale、offset，不再逐 head 启动量化并拼接结果。
K、V 保持各自的分组方向，head 边界、尾组 padding、MSB-first 位序和逐级降位公式不变。
有限值检查合并到该 kernel，每份 K 或 V 载荷只回传一次错误标记。
输入支持非连续二维布局；`backend='torch'` 保留逐 head 参考实现，
CPU、非 FP16/BF16/FP32 或 group size > 4096 继续走兼容路径。

`frame_mean_query` 编码中的 RoPE 前 Q 捕获通过一次 kernel 完成转换与 token 均值，
保留各 Q head，FP32 累加并仅写出 `[Hq, D]`，不创建完整 FP32 Q 副本。
该捕获适用于 layer/head 两种压缩粒度，支持 head dimension ≤ 256、每帧
1–4096 token；其余情况使用原 PyTorch 归约。它不新增逐帧主机同步，
非有限均值继续交给闭段评分检查，保留整段回退行为。
均值按 FP32 容限验证；浮点归约顺序变化不承诺任意输入的分区逐位一致。

```bash
python -m unittest discover -s tests -p 'test_suprkv_p1_fusion.py' -v
python tests/benchmark_suprkv_p1.py --device cuda:0
TRITON_INTERPRET=1 python -m unittest discover -s tests -p 'test_suprkv_p1_fusion.py' -v
```

P1 基准分别测帧 Query 均值、K 首次 INT8、V 首次 INT8，报告预热时延与额外显存。
量化对照保留旧的逐 head CUDA 量化，避免把更换量化后端的收益算作批处理收益。
解释器测试仅用 NumPy nearest-even `rint` 模拟不支持解释执行的 `libdevice.nearbyint`；
其余量化寻址、分组、降位、打包和 Query 归约执行真实 kernel 代码。
解释器及离线编译均不能替代真实 GPU 的正确性与性能验证。

### Head 模式的批量问答路径

`--compression-granularity head` 在 CUDA、batch=1、推理模式且未启用
`--packed-attention` 时自动使用 `ragged_cache.py` / `ragged_kernels.py`。
持久帧保持原有紧凑格式；问题级缓存按各 head 的实际长度加生成预留空间连续存放，
不按最长 head 补齐。默认按 `budget_tokens` 逐 KV head 独立选帧，各 head 读取各自选中的帧（未传入 `budget_tokens` 的兼容调用按层共享选帧）。两种检索方式都支持逐 KV head 的 token 分区。

- 一个恢复 kernel 处理该层全部帧/head/高低分区：反量化、合并时间顺序、
  将存储坐标的 K 旋转到各 head 的逻辑坐标。分区索引本身有序，通过 lower_bound
  合并排名，避免每帧每 head 单独 argsort、反量化和拼接。
- 全部 GQA head 共用一次变长 attention 调用；使用 split-K 局部 softmax 和合并，
  通过 offsets 和 lengths 跳过不存在的 token。
- 生成时只旋转新 Q/K、把新 K/V 写入预留尾部。历史 K 不重复旋转、历史 KV 不逐步 cat。
  问答路径按实际 `qa_reserved_tokens`（`max(问题, 生成 prompt) + max_new_tokens`）预留每 head 尾部容量（未传入时默认预留 1024 token）；异常长输入超出容量时按需扩容。只复用单 token 的
  小型 attention 工作区，prefill 工作区用后释放。
- 问题级缓存可变，限同一问题顺序解码使用。检索 probe 写入临时尾部但不提交长度，
  不污染后续 prompt，也不修改持久帧或快照。新问题重新检索和创建问题级缓存。
- CUDA 不可用、batch 不受支持或窗口溢出时使用既有路径；显式 packed attention
  继续使用低位直接读取后端。`layer` 原流程保持不变。

正确性验证与固定输入基准：

```bash
CUDA_VISIBLE_DEVICES=1 python -m unittest discover -s tests -p 'test_suprkv_ragged.py'
CUDA_VISIBLE_DEVICES=1 python tests/benchmark_suprkv_ragged.py --output /tmp/ragged-bench.json
```

真实问答可用 `tests/benchmark_suprkv_memory.py --gpu 1 --max-questions 6`
包装 `bash run_suprkv.sh --compression-granularity head`；加 `--legacy-head`
可在诊断中重放优化前的逐 head 路径，不改变生产开关。子路径微基准不能当作整模型加速比。

### 压缩 KV 的 CUDA 融合路径

`packed_kernels.py` 参考 KIVI 的按需解包、反量化后直接乘加思路，用 Triton 编译 CUDA kernel；无需编译或安装 `kivi_gemv`。它保持本项目的 INT16 容器、MSB-first 位序、FP32 scale/offset、`code * scale - offset` 和逐级 16→8→4→2 位降精度。K 按 channel 分组，V 按 token 分组，尾组保留原有参数。反量化先舍入到模型 dtype，再参与乘法。

CUDA 上的量化、降位、反量化默认使用 Triton；CPU 或不支持的输入保留 PyTorch 路径。`backend='torch'` 可强制数值参考实现，`backend='triton'` 可显式要求 GPU kernel。新增 `packed.matmul(left, transpose=True)` 计算 QK，`transpose=False` 计算 PV，支持 GQA 和 FP16/BF16/FP32；短 query 使用 split-K GEMV，多行 query 使用分块 GEMM，不创建完整浮点 KV。单独调用这些接口不会改变 attention 后端。

量化、降位和独立反量化的 token 数、打包长度、参数组数及输入步长使用运行时参数，并关闭这些参数的值/对齐特化。逐帧、逐层高分区长度变化会复用同一个 kernel，不再为每种长度编译一份。dtype、位宽、分组大小等格式仍可以产生不同 kernel。首次压缩直接调用 `quantize(..., bits=8)`：kernel 内先计算 INT16 code，再执行完全相同的整数降位算式，直接写出 INT8 载荷；不分配中间 INT16 缓存。后续降位同时写出新的 code 和 scale。CPU/PyTorch 参考仍逐级执行，量化数值、尾组规则及缓存预算策略保持一致。

变长形状的性能回归需计入首次编译，不能只测预热后的固定矩阵。可从 observation 结果中提取每层实际保留长度，回放首次量化、后续降位及反量化；`--cache-dir` 指向新的目录时包含冷编译，脚本也报告每阶段的 kernel 变体数。此回放使用随机 BF16 KV，重放最终量化帧层的形状和位宽，不重放视频模型或全部预算事件。

```bash
python tests/benchmark_suprkv_quantization.py \
  --observation-result results/rvs_observation/RUN_ID/result.json \
  --cache-dir /tmp/rekv-quantization-fresh-cache
python -m unittest discover -s tests -p 'test_suprkv_quantization_dispatch.py' -v
```

一次已保存 observation 的 3,304 个量化帧层包含 42 种长度（70–114 token）。RTX 4090 上用独立冷缓存回放：修复前首次 INT8 量化 23.43 秒、继续降位 4.58 秒、反量化 17.56 秒；修复后分别为 2.76、0.73、1.11 秒。量化/降位/反量化变体由 84/83/156 降为 1/1/4；重复回放不新增变体。该数据用于定位并验证编译回归，不代表完整模型加速倍数。

也通过 observation 原服务复跑了保存结果 `ba9c334156f75e33ae3f3f8b` 的完整参数：`ego:0`、150 帧、0.5 FPS、BF16、预算 8192、top-k 32、9 个问题。复跑在 RTX PRO 5000 72GB 上使用新的 Triton 缓存目录，包含首次编译时间。与原保存结果相比，量化阶段从 31.65 秒降到 2.95 秒，KV 读取/反量化/拼接从 21.40 秒降到 2.74 秒。所有回答文本、检索帧、整个时间线的帧层状态及持久字节数（449,224,164）完全相同。历史运行与复跑的其他阶段也有时延变化，不能将完整运行时差全部归因于本次 kernel 修改。

完整问答融合路径需要显式启用：

```bash
python -m video_qa.run_eval --method suprkv --dataset rvs_ego --packed_attention
```

Python 接口使用 `StreamingConfig(packed_attention=True)`；直接注入模型的 `OneVisionEngine` 配置字典也接受 `packed_attention=True`。默认值为 `False`，因为已驻留浮点 KV 的连续 decode 仍可能比压缩路径更快。

启用后，检索按位宽合并不可变缓存的副本，只复制压缩码和参数，不重新量化。K 的帧尾补齐到 group 边界，补齐位置不参与 softmax。问答缓存持有这些压缩副本、位置/旋转参数及一个浮点生成尾部；首次查询文本仍不写回视频缓存。融合 kernel 完成反量化、Key 的 RoPE 位置差旋转、QK、在线 softmax 和 PV，并通过 split-K 合并多个分块结果，不分配完整浮点 KV 或完整 attention logits。混合位宽、未压缩 low/sink、GQA 和帧内删 token 均保留原位置语义。

这条路径用于单 batch、head_dim ≤ 256、CUDA/Triton 的推理。问答总长度在 local window 内时保持压缩；超出 window 时恢复已有 sliding-window/sink 路径。CPU、训练和缺少 Triton 的情况使用原路径。默认问答 window 已包含检索 token、生成 token 和额外余量。分块归约与原 attention 的浮点运算顺序不同，验证使用 dtype 对应误差容限，不要求 attention 输出逐位相同。

合成基准（不加载模型，不包含 JIT；同步后的主机延迟中位数，峰值为该次调用相对已驻留输入的新增 PyTorch 分配）：

```bash
python tests/benchmark_suprkv_packed.py --device cuda:1 --tokens 4096 --frames 16 --bits 4 --repeats 20
python -m unittest discover -s tests -p 'test_suprkv_packed_attention.py' -v
python -m unittest discover -s tests -p 'test_suprkv_quantization.py' -v
```

本机 RTX 4090，PyTorch 2.10.0+cu130，FP16 输入、4-bit KV、16 个 Q head / 4 个 KV head、head_dim=128、4096 个缓存 token / 16 个块、单 token query，预热 3 次后取 20 次中位数：

| 操作 | 参考路径 | 融合路径 |
| --- | ---: | ---: |
| QK（参考包含 PyTorch 解包和 GQA 展开） | 0.377 ms | 0.149 ms |
| PV（参考包含 PyTorch 解包和 GQA 展开） | 0.341 ms | 0.127 ms |
| 准备缓存并执行一次 attention | 2.399 ms | 0.882 ms |
| 上一行的新增分配峰值 | 44.000 MiB | 4.425 MiB |
| 缓存已准备后的单次 attention | 0.269 ms | 0.646 ms |

attention 参考使用已经加速的 Triton 反量化，拼接后一次性旋转 K，再运行现有 flash attention；融合路径包含压缩块合并。两者共用预先构造的输入和位置表。这里完整压缩 attention 的收益主要是首次准备和工作显存，持续 decode 仍有代价，因此保持可选。16-token query 的 PV GEMM 在同次测试中为 0.349 ms（参考）和 0.355 ms（融合），并非所有形状都会加速。

尾组的准备成本也不可忽略：改成 16 块 × 196 token（`--tokens 3136 --frames 16 --bits 4 --queries 1`）后，准备加 attention 为 2.346 ms（dense）与 3.785 ms（packed），新增峰值分别为 33.781 MiB 与 8.438 MiB；缓存已准备后的单次 attention 为 0.240 ms 与 0.625 ms。当前补齐与复制由 PyTorch 发起，196-token 帧的这组测试没有延迟收益，主要节省工作显存，不能直接套用 256-token 整组块的加速比例。

基准区分「反量化后 attention」「准备压缩副本后 attention」和两种已经准备好的 decode 路径，避免把一次性反量化成本计入每个 decode token。它不包含帧检索评分、输入/位置表构造、Python 模型前向、真实视频或完整回答，不能作为端到端速度结论。压缩块合并会暂时增加压缩副本和尾组 padding，实际收益与帧数、保留 token 数、分组大小及生成长度有关。

闭段评分按层批量处理同段各帧：每层 summary Q 的 FP32 转换、文本 token 均值和 GQA 分组均值只计算一次，Q/K 有限值检查合并为每层一次主机同步。单帧和批量评分都在 FP32 中聚合、点积和计算帧内均值，评分内部禁用 autocast，保留 RoPE 前 K 和原有 GQA 映射；持久 KV 精度不受影响。各帧仍使用自己的分数均值划分高低分区。分类先计算高低分位置，再复用索引提取 K/V；索引提取产生独立 storage，不再额外 clone。任一层评分失败仍回退整个段，并释放评分 Key；批量临时张量只保留一层，预算执行前释放。相较此前 FP64，极接近阈值的 token 可能因舍入改变分区。

`test_suprkv_scoring.py` 对照逐帧评分，覆盖 CPU/CUDA、FP16/BF16/FP32/FP64 输入统一输出 FP32、1/2/8/32 帧、均值相等的 token、非有限输入、整段失败回退、快照与账本；另用显式 GQA 展开的 FP64 参考验证数值误差，并检查 autocast 下仍输出 FP32。数值对照采用 `rtol=1e-5, atol=1e-6`。闭段微基准可以使用修改前保存的 `cache.py` 对比：

```bash
python tests/benchmark_suprkv_scoring.py --baseline /tmp/rekv-scoring-cache-before.py
```

以下为切换 FP32 前的历史 FP64 评分基准，不代表当前 FP32 版本的耗时。RTX 4090、28 层、每帧 196 token、4 个 KV head、head_dim=128、BF16 缓存、32 个 summary token；每组预热 2 次，交替执行新旧版本，取 5 次中位数，计时前后同步 CUDA：

| 段长 | 原逐帧闭段 | 按层批量闭段 |
| --- | ---: | ---: |
| 1 帧 | 36.26 ms | 28.90 ms |
| 2 帧 | 62.60 ms | 35.71 ms |
| 4 帧 | 110.91 ms | 33.52 ms |
| 8 帧 | 141.24 ms | 55.47 ms |
| 32 帧 | 577.82 ms | 225.10 ms |

该基准包含评分、分区和缓存登记，不包含模型前向、summary 生成或量化，不能作为端到端加速比例；不同段长的独立测量也会受系统调度影响。批量处理会增加临时显存：本次 32 帧闭段的峰值增量相比原实现多约 42 MiB，持久缓存内容不变。省略 `--baseline` 仅测当前版本。

```bash
python -m unittest discover -s tests -p 'test_suprkv_*.py' -v
python -m unittest discover -s tests -v
```

测试包含 observation 数值对照、真实位打包、逐级预算策略、保护区逐值一致性、层间变长缓存、小型 Qwen 前向、同进程顺序事件、单次模型构造计数、reset 不重载模型、CUDA 缓存禁止 offload、编码/summary 后切回问答的一致性、激活去重和异常清理。真实模型短视频结果保存在运行时指定的 `--output` 中。

## 与原 ReKV 的关系

原 `video_qa/base.py` 在每个评测实例中调用一次模型加载，`ReKVStreamVQA` 依次调用同一个对象的 `encode_video()` 和 `question_answering()`；原缓存管理器使用 CPU offload。README 描述了跨进程/跨 GPU 的分离能力，但当前流式评测入口没有单份模型的跨进程并发前向实现。新增后端不修改原缓存管理器，通过 `run_eval --method suprkv` 选择；ReKV 使用默认方法或显式指定 `--method rekv`。

新增后端同样在调用方进程中加载一次模型，按 `append_frame → ask（完成回答）→ append_frame` 顺序执行。与原 ReKV 的主要区别是新增后端将压缩缓存保留在 GPU，按预算执行量化和淘汰。旧版新增后端的 `ask_async()`、延迟取结果的 `answer()`、队列和超时配置已移除；改用同步 `ask()`。

模型直接加载时默认按 checkpoint `config.json` 中定义的精度（`dtype='auto'`；CPU 上回退为 FP32）加载；observation 网页注入的模型可使用 FP16、BF16 或 FP32。sink、recent、评分暂存与未压缩帧保留模型 dtype，反量化恢复同一 dtype。FP32 使用 PyTorch attention，CUDA 上的 FP16/BF16 使用现有 Triton attention。预算仍以 FP16-token 等价字节定义，FP32 张量按实际 4 字节计入账本。`bits`/`bit_order` 中的兼容键 `16` 表示未量化状态，真实浮点精度由 `cache_dtype` 或 `full_precision_dtype` 指明。
