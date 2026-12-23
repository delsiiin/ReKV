# 实验：KV Cache Memory 帕累托前沿与随帧数峰值显存曲线

本目录（`experiments/kv_memory_pareto_and_peak/`）实现 `llava_ov_7b` 在 `rvs_ego` 上的双子图联合对比实验，所有代码与输出 **100% 位于本目录内**，不修改任何外部文件。

## 1. 参数与实验设置（严格对齐 `run_methods.sh`）

- **统一模型与数据集**：固定为 `--model llava_ov_7b`、`--dataset rvs_ego`。
- **方法配置**：
  - `rekv`、`streamkv`、`infinipot`、`streamingtom`、`livevlm` 完全遵循 `run_methods.sh` 中的默认参数（例如 `livevlm --cache_size 12000`、`infinipot --sample_fps 2 --block_size 41 --compress_frame_num 31 --max_frames_num 768`、`streamingtom` 默认无界 OQM 等）。
  - `suprkv` 除 `budget_tokens`（扫描 `2048 / 4096 / 8192 / 16384`）外，其余参数完全遵循 `run_methods.sh` 中的 `suprkv_args`。
  - 右子图另含 `native`（无压缩全上下文推理基线，测至实测 OOM 点）。
- **单卡串行实测**：通过 `--gpu <ID>` 在单张空闲 GPU 上按顺序依次在独立子进程中运行各方法，避免多进程主机内存与 PCIe 带宽争用。

## 2. 复现命令（在仓库根目录 `/home/zmw/ReKV` 执行）

```bash
# 1. 在单张空闲 GPU（如 GPU 2）上依次串行实测各方法峰值显存与 1 小时持久 KV 占用
/home/zmw/miniconda3/envs/rekv/bin/python -m experiments.kv_memory_pareto_and_peak.collect_peak_memory \
    --gpu 2 --resume

# 2. 汇总 RVS-ego 准确率与实测 1 小时持久 KV 内存（GPU + CPU Offload, GiB/hour）
/home/zmw/miniconda3/envs/rekv/bin/python -m experiments.kv_memory_pareto_and_peak.collect_pareto

# 3. 使用 Matplotlib 生成左右双子图（输出 outputs/fig_pareto_and_peak_memory.pdf 与 .png）
/home/zmw/miniconda3/envs/rekv/bin/python -m experiments.kv_memory_pareto_and_peak.plot_pareto_and_peak
```
