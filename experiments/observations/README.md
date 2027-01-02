# DiP-KV Observation Verification Experiments (Section 3 & Figure 2)

本目录（`experiments/observations/`）严格依据 [`experiments_design.md`](experiments_design.md) 实现 **Section 3 (Observations 1–3)** 与 **Figure 2 (`fig2a` / `fig2b` / `fig2c`)** 的完整实测与矢量 PDF 导出管线。所有代码、测试与产物均 100% 收敛于本目录，不修改任何仓库外部文件。

## 1. 目录结构

```text
experiments/observations/
├── experiments_design.md          # 实验设计规格文档
├── README.md                      # 本文档（复现命令与产物说明）
├── collect_observations.py        # GPU 因果流式采集脚本（按视频落盘，支持多卡与断点续跑）
├── aggregate_and_plot.py          # 纯 CPU 汇总、95% Bootstrap CI、指数衰减拟合与三图 PDF 导出
├── smoke_test.py                  # 单视频 16 帧冒烟验证（数值一致性、因果性、rewind 不变性）
└── outputs/
    ├── config.json                # 完整运行配置、git commit 与依赖版本
    ├── summary_metrics.json       # 与 paper.tex TBD_1a..TBD_3b 一一对应的汇总指标
    ├── summary_table.md           # 可读审计表（含 RVS-Ego / RVS-Movie 分拆）
    ├── per_video/                 # 每视频独立 JSON（支持 --resume 断点续跑）
    ├── showcase_candidates/       # 自动筛选的真实数据定性展示素材（.npz / .json）
    └── plots/
        ├── fig2a_intra_frame_self_info.pdf        (+ .png)
        ├── fig2b_head_spatial_specialization.pdf  (+ .png)
        └── fig2c_head_temporal_retrieval.pdf      (+ .png)
```

## 2. 复现命令（在仓库根目录 `/home/zmw/ReKV` 执行）

### 2.1 单视频最小冒烟验证（独立临时目录，验证后自动清理）

```bash
CUDA_VISIBLE_DEVICES=3 /home/zmw/miniconda3/envs/rekv/bin/python \
    -m experiments.observations.smoke_test --sample-id movie:4 --max-frames 16
```

### 2.2 全量 RVS（`RVS-Ego` + `RVS-Movie`）观察实验采集

```bash
/home/zmw/miniconda3/envs/rekv/bin/python -m experiments.observations.collect_observations \
    --gpus 3 \
    --splits ego movie \
    --sample-fps 0.5 \
    --dtype float16 \
    --resume \
    --output-dir experiments/observations/outputs
```

> 支持多卡并行（如 `--gpus 2,3`）和断点续跑（`--resume` 自动跳过 `outputs/per_video/` 中已完成视频）。

### 2.3 纯 CPU 汇总统计并导出三张矢量 PDF 图

```bash
/home/zmw/miniconda3/envs/rekv/bin/python -m experiments.observations.aggregate_and_plot \
    --output-dir experiments/observations/outputs
```

## 3. 导出图表与设计对照

| 导出文件 | 对应观察与论文锚点 | 包含内容 |
| :--- | :--- | :--- |
| `outputs/plots/fig2a_intra_frame_self_info.pdf` | **Obs. 1** (`sec:obs-intra`, `TBD_1a`, `TBD_1b`) | 真实 RVS 帧的 4 组对齐 $14\times 14$ 网格叠加（QA Target / $\|v_i\|_2$ / Prior $\pi_i$ / Self-Info $\psi_i$）+ 全量 Matched-Budget 柱状图（QA Evidence Recall 与 Uniform Sink Leakage，含 95% CI）。 |
| `outputs/plots/fig2b_head_spatial_specialization.pdf` | **Obs. 2** (`sec:obs-head-spatial`, `TBD_2a`, `TBD_2b`) | 同一帧 $f_t$ 在层 $\ell^\star$ 的 3 个差异最显著 KV Head 与 Layer-Shared Avg. Mask（标出稀疏头丢弃峰与低创新填充）+ $4\times 4$ Inter-Head Mask IoU 矩阵 + Per-Head Nucleus Size 柱状图。 |
| `outputs/plots/fig2c_head_temporal_retrieval.pdf` | **Obs. 3A & 3B** (`sec:obs-head-temporal`, `TBD_3a`, `TBD_3b`) | 顶部：逐 KV Head 历史帧选择矩阵与等 Token 预算打包帧数；左下：局部窗口 $q_1\text{–}q_3$ 与话题切换 $q_4$ 真实多问激活光栅；右下：经验重激活概率随 $\Delta k$ 衰减曲线（95% CI、Memoryless 基线与 $\gamma^{\Delta k}$ 拟合）。 |
