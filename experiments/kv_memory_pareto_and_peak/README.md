# 实验：KV Cache Memory 帕累托前沿与随帧数峰值显存曲线

本目录（`experiments/kv_memory_pareto_and_peak/`）实现 `llava_ov_7b` 在 `rvs_ego` 上的双子图联合对比实验，所有代码与输出 **100% 位于本目录内**，不修改任何外部文件。

## 1. 参数与实验设置（严格对齐 `run_methods.sh`）

- **统一模型与数据集**：固定为 `--model llava_ov_7b`、`--dataset rvs_ego`。
- **方法配置**：
  - `rekv`、`streamkv`、`infinipot`、`streamingtom`、`livevlm`、`mukv`、`hermes` 完全遵循 `run_methods.sh` 中的默认参数（例如 `livevlm --cache_size 12000`、`infinipot --sample_fps 2 --block_size 31 --compress_frame_num 21 --max_frames_num 768`、`streamingtom` 默认无界 OQM、`mukv --granularities 49,196,784 --keep_ratio_{49,196,784} 0.1/0.1/0.8`、`hermes --kv_size 6000 --encode_chunk_size 16` 等）。
  - `suprkv` 除 `budget_tokens` 与同步缩放的 `qa_budget_tokens`（扫描 `2048 / 4096 / 6144 / 8192 / 10240`，即 `2K / 4K / 6K / 8K / 10K`）外，其余参数完全遵循当前默认模式及 `run_methods.sh` 中的 `suprkv_args`（`--scoring_strategy frame_info_nucleus`、`--scoring_scope frame` 默认 `batch_1`、`--rate_policy info_bottleneck`、`--qa_decay 0.9`、`--compression-granularity head`）。
  - 右子图测量全部方法随输入帧数增至 `3,000` 帧（`0.5 FPS`，含 `native` 全上下文推理基线至实测 OOM 点）的峰值显存与 CPU 卸载内存；左右子图默认均展示 `SuPr-KV` `budget_tokens = qa_budget_tokens = 6144`（`6K`）档位的实测数据（可通过 `--suprkv-pareto-profiles` 与 `--suprkv-peak-profile` 切换）。
- **单卡 / 多卡隔离实测**：`collect_peak_memory` 通过 `--gpus` 支持任意 1 张或多张 GPU，为每张 GPU 维护独立单进程任务队列（每卡同一时刻仅运行 1 个子进程），互不干扰显存峰值统计。

## 2. 复现命令与参数说明（在仓库根目录 `/home/zmw/ReKV` 执行）

### 2.1 实测峰值显存与 1 小时持久 KV（`collect_peak_memory`）

```bash
/home/zmw/miniconda3/envs/rekv/bin/python -m experiments.kv_memory_pareto_and_peak.collect_peak_memory [参数]
```

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--gpus` / `--gpu` | `0,1` | 逗号分隔的 GPU ID，支持单卡（如 `0`）或任意多卡（如 `1,2`、`0,1,2,3`）并行隔离调度。 |
| `--profiles` | 全部 13 项 | 仅运行指定的方法子集（空格分隔）；运行结束后仍会自动合并 `outputs/per_method/` 下全部已有结果。可选：`rekv`、`streamkv`、`infinipot`、`streamingtom`、`livevlm`、`mukv`、`hermes`、`native`、`suprkv_2k`、`suprkv_4k`、`suprkv_6k`、`suprkv_8k`、`suprkv_10k`。 |
| `--resume` | 关闭 | 跳过 `outputs/per_method/` 中已存在 `.json` 的方法，仅补跑缺失项并重新合并 `peak_memory_vs_frames.json`。 |
| `--frames` | `32 96 256 512 768 1024 1408 1800 2400 3000` | 自定义测试帧数检查点（空格分隔，如 `--frames 32 256 1800`）；`native` 默认额外包含 `1280 1600`。 |
| `--model` | `llava_ov_7b` | 评测模型（本实验限定 `llava_ov_7b`）。 |
| `--video-path` | `data/rvs/ego/videos/20bc995f-...mp4` | 主测试视频路径（超过 1 小时自动衔接同分辨率 RVS-ego 视频）。 |
| `--question` | `Did I serve gruel before serving potato balls?` | 各检查点使用的探针问答问题。 |
| `--output-dir` | `experiments/kv_memory_pareto_and_peak/outputs` | 输出目录（包含 `per_method/` 与汇总文件 `peak_memory_vs_frames.json`）。 |

常见用法示例：

```bash
# 单卡顺序跑全量方法
/home/zmw/miniconda3/envs/rekv/bin/python -m experiments.kv_memory_pareto_and_peak.collect_peak_memory \
    --gpus 0

# 指定任意多卡并行跑全量方法（例如 GPU 1,2,3）
/home/zmw/miniconda3/envs/rekv/bin/python -m experiments.kv_memory_pareto_and_peak.collect_peak_memory \
    --gpus 1,2,3

# 仅补跑指定方法（如 MuKV 与 HERMES），并自动与已有结果合并
/home/zmw/miniconda3/envs/rekv/bin/python -m experiments.kv_memory_pareto_and_peak.collect_peak_memory \
    --gpus 1,2 --profiles mukv hermes

# 断点续跑：跳过已完成的方法，仅跑新增或缺失项
/home/zmw/miniconda3/envs/rekv/bin/python -m experiments.kv_memory_pareto_and_peak.collect_peak_memory \
    --gpus 1,2 --resume
```

### 2.2 汇总帕累托数据与统计表（`collect_pareto`）

汇总各方法的 RVS-ego 准确率与 1 小时持久 KV 内存（GPU + CPU Offload，GiB/hour），输出 `outputs/pareto_rvs_ego_kv_hour.json` 与 `outputs/summary_table.csv`：

```bash
/home/zmw/miniconda3/envs/rekv/bin/python -m experiments.kv_memory_pareto_and_peak.collect_pareto \
    [--output-dir <输出目录>] \
    [--overrides <准确率覆盖JSON路径>]
```

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--output-dir` | `experiments/kv_memory_pareto_and_peak/outputs` | 读取 `peak_memory_vs_frames.json` 并写出汇总文件的目录。 |
| `--overrides` | `experiments/kv_memory_pareto_and_peak/manual_rvs_ego_overrides.json` | 可选手动准确率覆盖文件路径。 |

### 2.3 绘制双子图（`plot_pareto_and_peak`）

根据汇总 JSON 生成矢量 `.pdf` 与 300-DPI `.png` 双子图：

```bash
/home/zmw/miniconda3/envs/rekv/bin/python -m experiments.kv_memory_pareto_and_peak.plot_pareto_and_peak \
    [--pareto-json <路径>] \
    [--peak-json <路径>] \
    [--out-base <输出前缀>] \
    [--suprkv-pareto-profiles suprkv_6k] \
    [--suprkv-peak-profile suprkv_6k] \
    [--show-pending-kv-guides | --hide-pending-kv-guides]
```

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--pareto-json` | `outputs/pareto_rvs_ego_kv_hour.json` | 左子图数据文件。 |
| `--peak-json` | `outputs/peak_memory_vs_frames.json` | 右子图数据文件。 |
| `--out-base` | `outputs/fig_pareto_and_peak_memory` | 输出文件前缀（自动生成 `.pdf` 与 `.png`）。 |
| `--suprkv-pareto-profiles` | `suprkv_6k` | 左子图展示的 SuPr-KV 预算档位（可传多个或 `all`）。 |
| `--suprkv-peak-profile` | `suprkv_6k` | 右子图展示的 SuPr-KV 预算档位（如 `suprkv_2k`、`suprkv_4k`、`suprkv_6k`、`suprkv_8k`、`suprkv_10k`）。 |
| `--show-pending-kv-guides` | 关闭 | 在左子图顶部标注尚缺 RVS-ego 准确率的实测 KV 位置刻度（`--hide-pending-kv-guides` 可显式关闭）。 |

### 2.4 补充评测缺失的 RVS-ego 准确率（`run_missing_rvs_ego`，可选）

若某个方法在 `results/` 中尚无 RVS-ego 评测结果，可用本脚本将评测隔离输出至 `outputs/rvs_ego_runs/` 并自动刷新帕累托汇总：

```bash
/home/zmw/miniconda3/envs/rekv/bin/python -m experiments.kv_memory_pareto_and_peak.run_missing_rvs_ego \
    --preset <方法名> \
    [--gpus 1] [--num-chunks 1] [--max-samples 0] [--resume] [--skip-scoring]
```

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--preset` | 必填 | 待评测预设：`rekv`、`streamkv`、`infinipot`、`streamingtom`、`livevlm`、`mukv`、`hermes`、`suprkv_2k`、`suprkv_4k`、`suprkv_6k`、`suprkv_8k`、`suprkv_10k`。 |
| `--gpus` | `2` | 使用的 GPU ID（逗号分隔，可单卡或多卡）。 |
| `--num-chunks` | `1` | 数据集切分片数（多卡时通常与 GPU 数一致）。 |
| `--max-samples` | `0` | 评测样本上限，`0` 表示全量 RVS-ego。 |
| `--resume` | 关闭 | 启用断点续跑。 |
| `--skip-scoring` | 关闭 | 仅生成预测结果，跳过外部评分脚本。 |
| `--runs-root` | `outputs/rvs_ego_runs` | 隔离输出根目录。 |

## 3. 手动填入或覆盖左图准确率数据

1. 编辑 `experiments/kv_memory_pareto_and_peak/manual_rvs_ego_overrides.json`，将对应键（如 `suprkv_2k`、`suprkv_4k`、`suprkv_6k`、`suprkv_8k`、`suprkv_10k`、`rekv`、`streamkv`、`infinipot`、`streamingtom`、`livevlm`、`mukv`、`hermes`、`native`）下的 `"accuracy_pct"` 设为百分数数值（如 `54.80`；保持 `null` 则自动从 `results/` 或 `outputs/rvs_ego_runs/` 读取 `results.json`）。
2. 在仓库根目录执行以下两条命令即可刷新汇总表与图表（无需重跑 GPU）：

```bash
/home/zmw/miniconda3/envs/rekv/bin/python -m experiments.kv_memory_pareto_and_peak.collect_pareto
/home/zmw/miniconda3/envs/rekv/bin/python -m experiments.kv_memory_pareto_and_peak.plot_pareto_and_peak
```
