# 实验：KV Cache Memory 帕累托前沿与随帧数峰值显存曲线

本目录（`experiments/kv_memory_pareto_and_peak/`）实现 `llava_ov_7b` 在 `rvs_ego` 上的双子图联合对比实验，所有代码与输出 **100% 位于本目录内**，不修改任何外部文件。

## 1. 参数与实验设置（严格对齐 `run_methods.sh`）

- **统一模型与数据集**：固定为 `--model llava_ov_7b`、`--dataset rvs_ego`。
- **方法配置**：
  - `rekv`、`streamkv`、`infinipot`、`streamingtom`、`livevlm` 完全遵循 `run_methods.sh` 中的默认参数（例如 `livevlm --cache_size 12000`、`infinipot --sample_fps 2 --block_size 31 --compress_frame_num 21 --max_frames_num 768`、`streamingtom` 默认无界 OQM 等）。
  - `suprkv` 除 `budget_tokens`（扫描 `2048 / 4096 / 6144 / 8192 / 10240`，即 `2K / 4K / 6K / 8K / 10K`）外，其余参数完全遵循 `run_methods.sh` 中的 `suprkv_args`。
  - 右子图测量全部方法随输入帧数增至 `3,000` 帧（`0.5 FPS`，含 `native` 全上下文推理基线至实测 OOM 点）的峰值显存与 CPU 卸载内存；其中右图 `SuPr-KV` 曲线展示 `budget_tokens = 6144`（`6K`）的实测数据。
- **双卡隔离实测**：通过 `--gpus 0,1` 在 GPU 0、1 上维护每卡单进程隔离队列（每张 GPU 同时仅运行一个独立子进程），互不干扰显存峰值统计。

## 2. 复现命令（在仓库根目录 `/home/zmw/ReKV` 执行）

```bash
# 1. 使用 GPU 0, 1 两张卡实测所有方法至 3,000 帧的峰值显存与 1 小时持久 KV 占用
/home/zmw/miniconda3/envs/rekv/bin/python -m experiments.kv_memory_pareto_and_peak.collect_peak_memory \
    --gpus 0,1

# 2. 汇总 RVS-ego 准确率与实测 1 小时持久 KV 内存（GPU + CPU Offload, GiB/hour）
/home/zmw/miniconda3/envs/rekv/bin/python -m experiments.kv_memory_pareto_and_peak.collect_pareto

# 3. 使用 Matplotlib 生成左右双子图（输出 outputs/fig_pareto_and_peak_memory.pdf 与 .png）
/home/zmw/miniconda3/envs/rekv/bin/python -m experiments.kv_memory_pareto_and_peak.plot_pareto_and_peak
```

## 3. 手动填入或覆盖左图准确率数据

1. 编辑 `experiments/kv_memory_pareto_and_peak/manual_rvs_ego_overrides.json`，将对应键（如 `suprkv_2k`、`suprkv_4k`、`suprkv_6k`、`suprkv_8k`、`suprkv_10k`、`rekv`、`streamkv`、`infinipot`、`streamingtom`、`livevlm`）下的 `"accuracy_pct"` 设为百分数数值（如 `54.80`；保持 `null` 则自动从 `results/` 读取 `results.json`）。
2. 在仓库根目录执行以下两条命令即可刷新汇总表与图表（无需重跑 GPU）：

```bash
/home/zmw/miniconda3/envs/rekv/bin/python -m experiments.kv_memory_pareto_and_peak.collect_pareto
/home/zmw/miniconda3/envs/rekv/bin/python -m experiments.kv_memory_pareto_and_peak.plot_pareto_and_peak
```
