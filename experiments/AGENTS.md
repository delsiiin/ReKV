---
description: 论文图表实验目录（experiments/）的强约束规范：所有实验代码、测试与产物必须完全位于 experiments/ 内，仅允许只读引用外部模块与数据，严禁修改任何外部文件。
---

# `experiments/` Agent 工作规范（论文图表实验专用）

本目录（`/home/zmw/ReKV/experiments`）专门用于实现论文中的**图表与表格实验**（数据分析、消融对比、性能剖析、可视化绘图与 LaTeX/CSV 制表等）。后续在此开展工作的 Agent 必须严格遵守以下规范。

---

## 1. 核心红线（最高优先级，不可违背）

1. **所有新增与修改完全收敛于 `experiments/` 内**
   - 与实验相关的全部 Python 代码、Shell 启动脚本、配置文件、测试代码、中间缓存、日志、统计结果（`.csv` / `.json` / `.tex` / `.npz`）以及最终图表（`.pdf` / `.png` / `.svg`），**必须 100% 存放在 `experiments/` 及其子目录下**。
2. **严禁修改任何 `experiments/` 以外的文件**
   - **禁止**编辑、新建、重命名、覆盖或删除仓库其他位置的文件，包括但不限于：
     - 核心代码与工具：`model/`、`video_qa/`、`observation/`、`tests/`
     - 根目录脚本与配置：`run_methods.sh`、`run_observation.sh`、`prepare.sh`、`pyproject.toml`、`requirements.txt`、`README.md`、根 `.gitignore`
     - 外部数据与结果目录：`data/`、`results/`（仅允许**只读**读取已有数据集或历史评测结果，切勿向 `experiments/` 外写入新实验产物）
3. **开工前基线记录与结束前越界自检**
   - **开工前**：先运行 `git status --short` 查看工作区已有状态（用户可能在外部文件中有尚未提交的个人改动，**切勿动用 `git checkout` / `git restore` 覆盖或回滚用户原有的外部修改**）。
   - **结束前**：再次运行 `git status --short` 与 `git diff --name-only` 对照开工前基线，确保**本次任务新增或修改的所有文件 100% 位于 `experiments/` 路径下**。若 Agent 自身在执行过程中意外在外部生成了临时文件或改动了外部文件，必须仅针对本次误产生的外部变更进行清理与恢复，并在 `experiments/` 内改用非侵入方式实现。

---

## 2. 外部模块引用与非侵入式扩展指南

实验代码**可以直接导入并复用**仓库现有模块与环境依赖，但不得为迎合单个实验去改动外部源码。

### 2.1 导入路径与推荐启动方式

- 建议从仓库根目录 `/home/zmw/ReKV` 以模块形式运行实验，避免相对路径混乱：
  ```bash
  # 在仓库根目录执行（默认激活 rekv 环境，并按需指定 CUDA_VISIBLE_DEVICES）
  CUDA_VISIBLE_DEVICES=0 python -m experiments.<exp_name>.run
  ```
- 若提供支持直接执行的脚本（`python experiments/<exp_name>/run.py`），请在脚本顶部显式注入仓库根目录到 `sys.path`，但不修改任何外部环境文件：
  ```python
  from pathlib import Path
  import sys

  REPO_ROOT = Path(__file__).resolve().parents[2]  # 依据脚本所在层级调整到 /home/zmw/ReKV
  if str(REPO_ROOT) not in sys.path:
      sys.path.insert(0, str(REPO_ROOT))
  ```

### 2.2 常用可复用外部模块（只读引用）

- **模型与 KV 压缩方法**：
  - `model.suprkv`（如 `OneVisionEngine`、`StreamingConfig`、`StageProfiler` 等）
  - `model.rekv`、`model.streamkv`、`model.infinipot`、`model.streamingtom`、`model.livevlm`、`model.native`
  - `model.loading.load_pretrained`
- **数据集配置、采样与评测逻辑**：
  - `video_qa.datasets.DATASETS`、`video_qa.model_paths`、`video_qa.sampling`、`video_qa.base`、`video_qa.eval`
- **观察与注意力/分段分析工具**：
  - `observation`（例如 `observation.metrics`、`observation.segments`、`observation.spatial`、`observation.suprkv`）

### 2.3 当外部代码缺少探针或扩展点时的处理方式

当论文实验需要采集内部张量（如特定层/头的注意力权重、KV 字节开销、逐阶段耗时、裁剪前后分布）而现有接口未直接暴露时，**严禁修改 `model/` 或 `video_qa/`**，请按优先级采用以下非侵入方案：

1. **子类化与包装（Subclassing / Wrapping）**：在 `experiments/` 内定义子类或 Wrapper，重写所需方法并调用父类逻辑。
2. **Forward Hook 或受控上下文补丁（Context-Managed Patching）**：
   - 使用 PyTorch `register_forward_hook` / `register_forward_pre_hook` 采集激活与注意力信息，并在 `finally` 中 `remove()`。
   - 若需在运行时替换方法（Monkey-Patch），必须封装在 `contextlib.contextmanager` 中，在退出时完整恢复原方法与自定义属性（可参考 `observation/suprkv.py` 中 `borrowed_engine` 的保存与恢复写法），防止同一进程内多组对比实验相互污染。
3. **局部最小复刻**：仅当外部函数内部耦合紧密、无法通过子类或 Hook 注入探针时，才在 `experiments/` 内复制最小必要函数并做实验定制，同时在文档字符串中注明原文件路径与改动点。

---

## 3. 实验目录结构与论文图表工程规范

### 3.1 推荐目录组织

建议按“公共工具 + 独立图表/实验主题子目录”组织，保持各实验高内聚、易复现：

```text
experiments/
├── AGENTS.md                  # 本规范文件
├── common/                    # （可选）跨图表共享的绘图主题、配色、字体、数据读取与统计工具
└── <exp_name>/                # 按图表编号或实验主题命名，如 fig2_attn_mass / tab2_budget_ablation
    ├── README.md              # 实验目的、完整复现命令、参数说明及对应论文图/表说明
    ├── collect.py             # GPU 推理 / 数据采集脚本（输出结构化中间数据到 outputs/）
    ├── plot.py / make_table.py# 纯绘图 / 制表脚本（仅读取 outputs/ 数据，秒级重绘论文样式）
    └── outputs/               # 该实验产生的所有中间数据、日志、PDF/PNG 图表、CSV/TeX 表格
```

### 3.2 “数据采集”与“图表渲染”解耦

- **先落盘中间数据，再独立绘图/制表**：GPU 推理与评测耗时较长，务必将采集到的数值结果连同实验配置元数据（模型、数据集、样本范围、FPS、预算参数、随机种子等）保存到该实验子目录的 `outputs/` 中（如 `.json` / `.csv` / `.npz`）。
- **轻量可重绘**：`plot.py` 或 `make_table.py` 应支持在不加载大模型、无 GPU 的条件下直接读取 `outputs/` 重新生成图表（调整字号、图例、色板、坐标轴范围等）。
- **论文级输出格式**：图表建议同时导出**矢量格式**（`.pdf`，供论文 LaTeX 直接插入，保证缩放清晰且字体嵌入规范）和**预览位图**（`.png`，高 DPI 便于快速查看）。

### 3.3 测试与版本控制注意事项

- **测试代码位置**：为实验编写的单元测试或小样本冒烟验证脚本，必须放在 `experiments/<exp_name>/` 或 `experiments/tests/` 下，**禁止**写入仓库根目录的 `tests/`。
- **关于 `.gitignore`**：仓库根目录 `.gitignore` 默认忽略 `*.json`、`*.jsonl`、`*.csv`、`*.png`、`*.log` 等文件。**严禁修改根目录 `.gitignore`**；若确有必要为 `experiments/` 定制忽略或白名单（`!`）跟踪规则，只允许在 `experiments/.gitignore` 内配置。
