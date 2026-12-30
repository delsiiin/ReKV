# RVS 本地注意力观察实验

在项目环境中启动：

```bash
conda activate rekv
bash run_observation.sh
# 浏览器打开 http://127.0.0.1:8765
```

服务默认读取 `data/rvs` 的 ego / movie 全部标注，从 Hugging Face 加载
`llava-hf/llava-onevision-qwen2-7b-ov-hf`，首次使用自动下载并缓存，可通过 `HF_HOME` 设置模型缓存目录。
默认在 `cuda:0` 上以 FP16 运行；网页可选择 FP16、BF16 或 FP32。
HTML、CSS、JavaScript 和计算结果均在本地，无 CDN 或前端构建步骤。
需要现有环境中的 torch、transformers 5.5.4、accelerate、numpy、Pillow、decord。
直接双击 HTML 无法执行模型计算，需要上述 Python 服务。

```bash
# 更换端口 / 显卡
CUDA_VISIBLE_DEVICES=1 bash run_observation.sh --port 8766
# 指定 Python，无需激活环境
PYTHON_BIN=/home/yangx/miniconda3/envs/rekv/bin/python bash run_observation.sh
# 远程机器运行时，可通过 SSH 将服务转发到本机
ssh -L 8765:127.0.0.1:8765 user@server
```

页面支持：切换 RVS 分组和视频、查看全部问题与原始标注、设置模型 dtype / 采样 FPS /
起始时间 / 视频末尾 token 数 N、生成或取消计算、切换观察层、查看逐帧图片 / mass 和 token 热力图、
在原图上定位 token、比较 attention mass 分布、生成所选问题的模型回答、
基于 vision encoder 输出距离自动分段、逐段主动总结、图片 token 对全部 summary 内容 token 的平均余弦相似度，
以及 summary Query → segment Key 的 softmax 前/后注意力热力图。
可下载完整 JSON、当前层帧统计 CSV 和图片 token 平均相似度 CSV。首次打开需点击「生成观察数据」；之后切换样本
默认自动计算，可关闭自动计算选项。参数变更后需点击生成按钮。

当前采集所选输入末尾窗口的注意力与帧 mass，并生成模型回答；默认启用新增的 segment 观察实验。
问题前后对照、K/V magnitude、K/V 冗余与有效数量、注意力熵的计算及接口已移除。
新结果使用 `schema_version=33`，`segment_experiment` 记录逐 token 相似度、segment 注意力及帧均值 Query / 信息核空间分布入口，
另存各语言模型层未池化的视频 / summary Key、hidden states、summary Query，以及用于 `frame_info_nucleus` 观察的视频 Value（`token_values/`）与帧内 Query 方差（`frame_query_vars/`）。旧缓存文件保留在磁盘上；
代码指纹变化会使新任务重新计算。更新后请重启服务并刷新页面。

## 输入与采样

- 默认：与 ReKV 相同的初始化提示词 + 视频特征，末尾 N 个**视频 token**作为 query 窗口，N 默认 32。
  可在页面“视频末尾 token 数 N”修改；窗口为整个视频序列的连续后缀，允许跨帧。
  N 必须是正整数且不超过实际视频 token 总数，超过时报错，不自动截断。
  所选问题不进入默认注意力观察输入；完成观察后追加问题生成回答。参考答案只用于对照展示。
- 可选：初始化提示词 + 视频特征 + ReKV 问题模板，取整个输入最后 32 个 token。
  短问题可能导致窗口同时包含视频和文本；可从完整 token 图和 JSON 查看确切范围。
- ego 使用 `range(0, source_frames, int(round(source_fps) / sample_fps))`；
  movie 使用 `np.linspace(0, source_frames - 1, int(source_frames * sample_fps), dtype=int)`，
  与 `ReKVStreamVQA.load_video` 一致。movie 源数组视为 1 FPS，按 mmap 读取。
- 先生成完整视频的采样索引，再筛选时间戳 `>= start_time` 的帧。网页「处理帧数 / 可选」填写正整数后，处理该数量的采样帧即结束；留空则处理到视频结束。如果剩余采样帧不足指定数量，则在视频结束时停止。
  API 的 `max_frames` 为正整数或 `null`，省略等同 `null`；没有固定总帧数上限，也不恢复服务启动参数 `--max-frames`。普通观察仍受模型上下文容量约束，超过时可减少处理帧数、降低采样 FPS 或调后起始时间。
  `start_time` 之前的帧不会编码，起始时间不根据问题区间自动调整。
- 不对处理器二次采样：`do_sample_frames=False`。帧列表与特征提取共用同一份 RGB 数组，
  页面展示源尺寸的 JPEG（quality=95），并记录源帧序号、真实时间戳和 token 区间。
  JPEG 为查看用有损副本；模型接收解码后的 RGB，不从 JPEG 重新读取。
- 视频特征提取遵循仓库 `_get_video_features`，每帧 token 数从实际输出推导；
  不额外插入标准多模态聊天接口的 video newline token。

## 图片 token 映射与 mass 分布

当前处理器直接将每帧缩放为 384×384，不做视频中心裁剪或 padding。
SigLIP 的 patch_size=14，形成 27×27 个 patch，再通过
`interpolate(mode='bilinear', align_corners=False)` 池化为 14×14 个视频 token。
输出 token 按行展开。界面通过实际池化采样坐标将空间网格映射回原图；
每个 token 的归一化坐标、参与池化的 patch 索引和权重保存在 JSON 的 `spatial.cells` 中。

图片中的橙色实线表示 token 空间网格，虚线表示参与池化的 patch 范围。
两者与帧内网格、全局 token 图联动：悬停图片或帧内网格、点击全局 token 图即可定位；
帧内网格支持方向键。坐标读数给出全局 token 序号、行列、原图像素边界、原始 mass 和帧内概率。
patch 网格仅覆盖预处理图像左上 378×378 像素；右侧和底部剩余 6 像素不分配空间锚点。
这是空间映射，不是独立感受野；视觉 Transformer 已在 patch 间混合信息。
对于不支持的裁剪/缩放配置会明确报错，避免给出错误坐标。

- 总 mass 分布条：历史文本、历史视频、观察窗口，三者之和约为 1。
- 逐帧柱状图：可显示原始 mass `M_f`，或历史视频内部占比 `M_f / sum_f M_f`。
  点击柱形定位图片，切换层时同步更新。
- 图片空间分布：默认按原始 token mass 着色，所有帧共用所选层的最大视频 token mass
  作为线性色阶上限；可切换为帧内条件概率并在当前帧内缩放，或关闭叠加 / 调整透明度。
  观察窗口 token 显示灰色，不混入历史评分。

## 模型回答

每次计算都会对所选问题生成真实模型回答，使用与观察实验**完全相同的已选视频帧**。
默认视频模式先采集窗口注意力，再在该完整 prefill 的 KV cache 上追加 ReKV 问题模板；
问题模式的观察输入已包含问题，直接复用其 prefill。观察钩子在观察 prefill 后移除；追加问题和生成回答均使用原生 SDPA，
回答的 query 不会改变之前的窗口统计，也不执行 ReKV 检索或 KV 淘汰。

回答使用贪心解码，默认最多 128 个新 token，可在界面设为 1–512。
遇到 EOS、回答长度上限或上下文上限停止，页面显示相应状态。
JSON `answer` 保存问题、回答文本、生成 token IDs、输入/输出 token 数、停止原因和耗时。
参考答案不输入模型。改变问题会清除旧回答；启用自动计算时会重新生成。

## 视觉特征距离、EMA 分段、主动 summary 与热力图

页面“03 / SEGMENT 观察”默认启用三步实验，也可关闭以仅运行原注意力和问答。
所有已选视频帧（包含末尾观察窗口）均参与分段。
分段使用 **vision encoder 输出的 patch 向量**：按 checkpoint 的 `vision_feature_layer`
从 `vision_tower` 的 `hidden_states` 选择视觉层，再应用 checkpoint 的 feature selection strategy。
向量取自多模态 projector 与空间池化之前，不使用语言模型 Key 或 hidden states。
当前 checkpoint 每帧有 729 个视觉 patch；相似度可视化仍对应语言模型输入的 196 个图片 token。
若 checkpoint 指定多个视觉层，则按其配置在特征维拼接。

对于相邻帧 t−1 / t 和相同空间 patch 位置 i，令 v 是上述视觉输出向量：

```
s[t] = sqrt(mean_i ||v[t,i]||_2^2 + epsilon)
d[t,i] = ||v[t,i] - v[t-1,i]||_2 / s[t]
D[t] = mean_i d[t,i]
similarity[t] = 1 / (1 + D[t])
tau[t] = max(epsilon, EMA[t-1])
boundary[t] = D[t] > tau[t] and current_segment_frames >= min_frames
EMA[t] = (1-alpha) * EMA[t-1] + alpha * D[t]
```

`epsilon=1e-6`。尺度按当前帧全部 patch 的向量范数计算；距离使用 FP32。
对应空间位置逐一计算后取平均，不先对整帧向量池化；跨 vision encoder 批次的相邻帧也正常比较。
阈值倍数固定为 `1`，不提供自定义输入；接口也只接受省略该参数或传入 `1`。
默认 `alpha=0.2`、`min_frames=1`，这两项仍可在页面设置。
第一对帧初始化 EMA、不产生边界；只有 1–2 帧时形成一段。若第一对帧已经发生切换，此初始化无法检出它。
先使用历史 EMA 判定，再更新（边界距离也纳入更新）。切分发生在当前帧之前，新段从当前帧开始。
最后一段可以少于 `min_frames`，不会丢弃或回并图片。
分段与相似度面板的表示类型、语言模型层选择独立，切换相似度表示不会重新分段。
页面给出距离 / 阈值曲线、逐对数值、判定原因，以及按段分组的全部图片。

每段使用同一 LLaVA-OneVision 模型与已提取的视频特征，在独立的新上下文中生成真实 summary。
系统提示词要求主动跟踪对象、人物、动作、文字/数字、时序变化和异常；段提示词要求按时间顺序
概括可见属性、数量、空间布局、动作与状态变化、可读文字、结果和区分相似事件的线索。
提示词仅允许有图片证据的因果关系，不推断采样帧之间的精确发生时间。
输入附上该段各帧真实时间戳；只输出约 60–100 词的事实性段落。
完整提示词保存在 `observation/segments.py` 和结果 JSON，页面可展开查看。
每段从新 cache 开始，不输入问题、参考答案、其他段图片或其他 summary；不改写原注意力和问答上下文。
默认贪心生成至多 192 token，界面允许 1–512；记录 EOS / 长度上限 / 上下文上限，截断时在段卡片提示。

热力图仅展示**每个图片 token 在所选 summary 全部内容 token 上的平均余弦相似度**：

1. 选择一段文字 summary、一个图片 segment 和其中的一帧。默认选择 summary 的来源段，也可跨段对照。
2. “相似度表示”可选 **Key states**（默认）或 **Hidden states**，两种表示在同一次计算中采集：
   - Key：各语言模型层 `k_proj` 输出，RoPE 前，拼接原生 KV heads。
   - Hidden：各 decoder block 在 attention 与 MLP 残差更新后的输出，未经过语言模型最终的 RMSNorm。
     第 1 层对应第一个 decoder block 的输出，不是输入 embedding；最后一层也取最终 RMSNorm 之前。
3. 图片表示来自原完整视频 prefill，各图片 token 分开保存。文字使用生成后可显示的 summary 重新分词，
   以原 `INIT_PROMPT + summary` 独立做纯文本 prefill，按相同位置采集 Key 和 Hidden。
   只保留每个内容 token 的向量，排除提示词、EOS 和聊天标记；不输入图片或生成指令。
   JSON `summary.tokens` 保存此次重新编码的 token 序号、ID、解码文本，与生成时的 `token_ids` 分开记录。
4. 令 X 为所选表示：`C[l,f,i,j] = cosine(X_summary[l,i], X_video[l,f,j])`。
   Key 与 Hidden 分别在各自的向量空间内计算，不混合两种表示。
   图片 token j 的显示分数为 `score[l,f,j] = mean_i C[l,f,i,j]`。
   先计算每对 token 的余弦，再对全部 summary 内容 token 取算术平均；不先平均 Key 向量。
   “全部层”再对层取平均。若任何参与平均的值未定义，或 summary 没有内容 token，对应分数显示灰色。

页面将这些平均分数按图片空间网格叠加回原图（当前模型每帧 196 个位置），
色阶为当前 summary / 帧 / 层下有效分数的 `[min, max]`，图例显示实际端点。
最小值为浅色、最大值为深青色；切帧或切层时重新缩放，跨图比较应读取原始分数。
所有分数相同时统一着色；无有效分数时显示灰色。CSV 和悬停读数保留原始余弦均值。
仅显示图片 token 的均值热力图，不展示文字 × 图片矩阵或单独文字 token 的选择器。
旁边额外展示剪枝图片：以该帧有效图片 token 分数的算术平均作为阈值，
严格低于阈值的 token 空间区域覆盖为不透明白色，其余区域显示原图（等于均值保留）。
阈值使用原始余弦均值，不使用色阶归一化值；切换 summary / 帧 / 层后同步更新。
页面显示阈值、剪枝数和比例。无效分数不参与阈值且保留原图区域；全部无效时不展示剪枝图。
遮罩沿用 `spatial.cells[].box`，不覆盖右侧和底部无 token 锚点的窄边缘。
该图是空间遮罩预览，不改变模型输入或 KV cache。
支持悬停读数、点击固定位置、方向键移动、切帧和切层。
面板内“相似度层”可选择全部层平均或单层，与页面顶部的注意力“观察层”独立；
切换 summary 或帧时保留表示类型与相似度层选择；切换表示时保留当前帧和层。
均值热力图、min–max 色阶、帧内均值剪枝和 CSV 同步使用所选表示；CSV 文件名与列记录 `key` / `hidden`。
CSV 每行是一个图片 token，包含 summary / 帧 / 层、参与平均的文字 token 数、
图片帧内与全局 token 序号、网格行列、平均余弦分数、帧内阈值和剪枝标记（1=剪去，0=保留，无效项为空）；索引从 0 开始。
这是**所选模型表示空间的观察量，未经语义匹配校准**；高余弦本身不等同于语义正确或摘要质量。
原图片表示的因果上下文与独立编码文字的上下文不同，解读结果时应保留这一条件。

JSON `segment_experiment` 保存分段参数、视觉特征来源/层/patch 数/维度、相邻距离、EMA 更新、阈值、边界及其原因、
段的帧索引 / 时间戳、实际 summary / token IDs / 提示词 / 停止原因，以及逐 token 相似度接口元数据。
`token_keys/video-{layer}.npy` 保存 `[帧数, 每帧 token 数, KV heads × head_dim]`，
`token_keys/summary-{summary_index}-{layer}.npy` 保存 `[内容 token 数, KV heads × head_dim]`。
`token_hidden/` 使用相同文件名，最后一维为语言模型 `hidden_size`，帧和 token 索引与 Key 文件相同。
保存模型原始精度（bfloat16 无 NumPy 原生支持时无损转换为 FP32）；切片读取，不常驻全部层表示。
服务通过 `GET /api/token-similarity/{job_id}?summary=0&frame=0&layer=all&representation=hidden` 按需返回
`[文字 token 数, 图片 token 数]` 矩阵、文字 token 元数据和帧的全局 token 起点。
`representation` 可为 `key` 或 `hidden`，省略时为 `key`；响应记录实际表示。
前端将矩阵沿文字 token 维度取平均后展示与导出。旧 Key-only 结果不能切换 Hidden，需重新生成。
索引从 0 开始，layer 可为 `all` 或层序号。矩阵从已完成任务的表示文件计算，不重新运行模型。
JSON 不内嵌全部 token 对，以控制结果大小；复现需保留同目录下的 `token_keys/` 与 `token_hidden/`。
磁盘占用随层数、帧数、token 数与表示维度线性增加；Hidden 向量更宽，会增加缓存大小。
新代码指纹使旧分段结果自动失效；更新后重启服务并重新生成一次以获得视觉分段和两种表示。
段的 `start_frame` 含起点、`end_frame` 不含终点；时间范围仅指首尾采样帧，不表示精确事件边界。
所有新参数均进入缓存指纹。关闭实验时不生成该字段。

## Summary Query → Segment Key 注意力观察

新增独立面板，与余弦相似度面板使用相同的图片网格、当前帧 min–max 色阶、
低于帧内均值的白色剪枝预览、空间悬停/键盘定位和 CSV 导出方式。
面板可独立选择 summary、图片 segment、段内帧和语言模型层，并同时展示 softmax 前、后的结果。

可选择 **RoPE 前后对比**（默认）、**RoPE 前**或 **RoPE 后**。前后两组使用相同的 summary、segment、层和遮罩。

- RoPE 前：取模型实际 `q_proj` / `k_proj` 输出。
- RoPE 后：直接在模型原生 attention dispatch 入口采集已应用 RoPE 的 Q/K，不自行近似旋转。
- summary 仍使用独立纯文本 prefill，图片 Key 使用原完整视频 prefill。
  RoPE 使用各自输入的原生位置编号，**不将 summary 重新定位到视频之后**。
  页面及接口记录 segment 和独立 summary 的位置区间；这仍是跨输入的 QK 对照。

逻辑 Key 序列为 `[所选 segment 的全部图片 token, summary 的全部内容 token]`。
每个 summary token 作为 Query，按原生 GQA 映射选择 KV head，单 head 维度为 d：

```
L[l,h,i,j] = Q[l,h,i] · K[l,kv(h),j] / sqrt(d)
M[j] = 0       if j belongs to the selected segment
M[j] = -inf    if j belongs to the summary (including the query token itself)
L_masked[l,h,i,j] = L[l,h,i,j] + M[j]
A[l,h,i,:] = softmax_j(L_masked[l,h,i,:])
pre[l,j] = mean_{h,i} L_masked[l,h,i,j], j in segment
post[l,j] = mean_{h,i} A[l,h,i,j], j in segment
```

计算中实际拼接图片 Key 与 summary Key，并在 softmax **之前**应用布尔 mask，
不是计算包含 summary 的 softmax 后再隐藏其显示。prompt 与其他 segment 的 Key 不纳入此次观察。
两组的 summary 权重和均为 0，segment 权重和约为 1；页面显示这两个校验量。
mask 用于分析分布，不更改模型 forward 中隐藏状态的生成过程。

“全部层平均”分别平均各层的 pre 和 post；必须先对每个 query、head 做 softmax，再平均，
不对已平均的 logits 做 softmax。计算按 head 和 query 分块处理。
Softmax 分母包含所选 segment 的全部帧、全部图片 token，而不是当前展示帧。
切帧只切出对应 token 分数，单帧 post 总和可小于 1。
无 summary 内容 token 时分数未定义，显示灰色且不展示剪枝。
RoPE 前后、softmax 前后各自使用当前帧实际 min–max 色阶和帧内均值剪枝阈值，比较时可读取原始数值。

各层的文件：
- `token_queries/summary-{summary_index}-{layer}.npy`：RoPE 前 summary Query。
- `token_queries_rope/summary-{summary_index}-{layer}.npy`：RoPE 后 summary Query。
- `token_keys/video-{layer}.npy`、`token_keys/summary-{summary_index}-{layer}.npy`：RoPE 前图片 / summary Key。
- `token_keys_rope/video-{layer}.npy`、`token_keys_rope/summary-{summary_index}-{layer}.npy`：RoPE 后图片 / summary Key。

Query 形状为 `[summary 内容 token 数, query_heads × head_dim]`，不保存视频 Query。
结果 JSON 的 `segment_experiment.segment_attention` 记录计算口径和接口：
`GET /api/segment-attention/{job_id}?summary=0&segment=0&frame=0&layer=all&rope=both`。
`rope` 可为 `pre` / `post` / `both`，省略时为 `pre`。frame 必须属于所选 segment。
响应 `variants` 返回每个 RoPE 模式的 softmax 前后均值向量、各帧权重和、segment 权重和、summary 权重和；
另记录 `masked_summary_tokens`、逻辑 Key 数量和原生位置范围。
顶层分数保留第一个 variant 的数值以兼容单模式调用，`requested_rope` 记录请求模式。
CSV 导出所显示的全部模式及其前后分数、阈值、剪枝标记、summary 权重和与 mask token 数。

这是带 segment-only mask 的跨输入观察，不是完整上下文中的原生注意力。
原有末尾窗口注意力、独立文字余弦相似度和问答计算仍保持各自口径。
更新后需重启服务并重新生成一次，以采集 RoPE 后状态；之后切换无需重新运行模型。

## 帧均值 Query / 信息核 Value-Innovation 空间分布

普通视频/问题观察启用分段后，新增独立的帧均值 Query / 信息核空间热图，与 summary–segment 面板双向联动
segment、帧和层；summary 来源和原面板的 RoPE 模式独立保留。

面板「评分策略」支持切换两种免摘要视觉评分：

- **帧均值 Query（`strategy=frame_mean_query`，默认）**：每层采集视频 `q_proj` 的 RoPE 前输出，沿每帧图片 token 维以 FP32 求均值，按原生 GQA head 对应计算 `QKᵀ / √head_dim`（不包含提示词、summary、其他段或因果遮罩），并分别展示平均 logits 与归一化范围内的 softmax 平均概率；剪枝预览以帧内有效分数的算术平均为阈值（低于均值剪去）。
- **信息核 Value-Innovation（`strategy=frame_info_nucleus`）**：同时结合帧均值 Query $\mu_q$、帧内与 GQA 组间全方差 $\sigma_q^2$、RoPE 前 Key $k_t$ 与 Value $v_t$，按 Tempered Log-MGF 计算后验查询路由概率 $\pi_t = \operatorname{softmax}_t\left(\frac{k_t \cdot \mu_q}{\sqrt{d}} + \frac{k_t^2 \cdot \sigma_q^2}{2 d \tau_{\mathrm{eff}}}\right)$ 与期望注意力输出 $\bar{y} = \sum_t \pi_t v_t$，分别展示 **Value-Innovation $\psi_t = \pi_t \|v_t - \bar{y}\|_2$**（在 `head=all` 跨头聚合及 `layer` 共享粒度下按各头 $\pi$ 加权 Value 均方根离散度做无量纲归一化）与 **Tempered Log-MGF $\pi_t$**；剪枝预览采用无超参 Scheffé $L_1$ 均值准则（保留 $\psi_t > \bar{\psi}$ 的高分 token，整帧/整段 $\psi$ 退化为常数时至少保留 1 个最高 $\pi_t$ 锚点 token）。

两种策略均支持切换 **Segment 分段**（同段全部图片 token）与 **逐帧独立（`frame`）**（仅本帧图片 token）；全部层视图最后平均各层结果。
“Head / GQA 组”支持三种视图：全部 Heads 平均（`head=all`）、单个 **KV Head（GQA 组平均，`head=kv:<h>`，与 `--compression-granularity head` 线上分区口径一致）**、以及单个 Query Head（`head=<q>`）。
逐帧独立 + KV Head（GQA 组平均）下的剪枝预览分别与 `--scoring_strategy {frame_mean_query,frame_info_nucleus} --scoring_scope frame --compression-granularity head` 的评分与剪枝公式一致（普通观察仍基于完整视频 prefill，流式上下文数值可能不同）。

保存 `frame_query_means/video-{layer}.npy` 与 `frame_query_vars/video-{layer}.npy`（均为 FP32，形状 `[视频帧数, query heads × head_dim]`），
复用 `token_keys/video-{layer}.npy` 与 `token_values/video-{layer}.npy`（仅保存视频帧 Value，不保存完整视频 Q 或 summary Value）。结果元数据位于
`segment_experiment.frame_query_attention`。接口为：

```text
GET /api/frame-query-attention/{job_id}?segment=0&frame=0&layer=0&head=kv:0&scope=frame&strategy=frame_info_nucleus
```

`layer` 支持 `all` 或从 0 开始的层号，frame 必须属于 segment。
可选 `head` 为 `all`（默认）、`kv:<kv_head>`（从 0 开始的 KV head GQA 组）或从 0 开始的 Query head 编号；可选 `scope` 为 `segment`（默认）或 `frame`；可选 `strategy` 为 `frame_mean_query`（默认）或 `frame_info_nucleus`。
返回 `pre_softmax`、`post_softmax`、`pre_frame_mean`、`post_frame_mean`、`frame_masses`、`segment_mass`、`scoring_strategy`、`pruning_rule`（`frame_info_nucleus` 时另含布尔数组 `pre_pruned`）与计算口径，
另含 `scope`、`head`、`head_mode`、`query_heads`、`kv_heads` 和 `kv_head`。CSV 记录 `query_head`、`kv_head`、`scope` 与 `scoring_strategy` 列。
旧缓存若缺少 `token_values/` 或 `frame_query_vars/`，仍可正常浏览 `frame_mean_query`，切换 `frame_info_nucleus` 时需重启服务、刷新页面并重新生成观察数据。
普通观察使用完整视频 prefill，实际压缩使用流式上下文；公式一致，Q/K/V 数值不保证一致。

## 原末尾窗口注意力计算口径

这是独立的**完整因果注意力 prefill**观察路径，不调用 ReKV 的 KV 淘汰或检索，
不修改现有评测推理。这样所选输入范围内的历史 token 都能被窗口观察。
使用模型原生 RoPE 和 SDPA 计算隐藏状态，并在语言模型每层截取 post-RoPE Q/K。
原窗口统计使用最后 W 个 query（视频模式 W=N，问题模式 W=32）。
query 与 heads 均分块处理；不保存完整序列长度 × 序列长度权重。
完整 prefill 的计算量仍随输入长度近似二次增长，降低采样 FPS 或调后起始时间可降低计算成本。

令序列长度为 T，窗口大小为 w（视频模式取 N，问题模式取 32），窗口 W=[T−w,T)，历史 P=[0,T−w)：

```
A[l,h,q,i] = causal_softmax(Q[l,h,q] K[l,h,i]^T / sqrt(d))
s[l,i] = mean_{h, q in W} A[l,h,q,i], i in P
s[all,i] = mean_l s[l,i]
M[f] = sum_{i in frame f intersect P} s[i]
p[i|f] = s[i] / M[f]
```

Softmax 分母包含因果可见的全部 key（包括窗口内部已可见的 key），随后仅截取 P。
因此历史 token 的 mass **不会被重新归一化到 1**。
JSON 中 `video_mass + text_mass + window_mass ≈ 1`，可用于审计分数。
GQA 根据 query head 对应的 KV head 展开后统计；所有 attention heads 等权。

帧内条件概率由 token mass 除以帧总 mass 得到，0 mass 时未定义。
跨层视图先平均重要性，再汇总帧 mass。最后一帧可能仅部分进入历史区；
灰色窗口 token 不计分，JSON 记录 `scored_tokens` 和 `window_tokens`。

参考 [SnapKV 官方实现](https://github.com/FasterDecoding/SnapKV/blob/main/snapkv/monkeypatch/snapkv_utils.py)
与 [论文](https://arxiv.org/abs/2404.14469) 的末尾窗口投票。这里对 query 取均值，
与其求和相差窗口大小这一常数，排名和帧内条件概率相同；不执行 pooling、top-k 选择或压缩。

## 结果与复现

结果保存到 `results/rvs_observation/<fingerprint>/`：每帧 JPEG 与 `result.json`。
JSON 包含完整样本、输入参数、采样策略、token 布局、每层及全部层平均的重要性、
帧统计、空间映射、模型回答、模型路径 / dtype / 层数 / head 数、软件版本及耗时。
缓存指纹包含参数、模型 ID、数据文件路径大小和修改时间、观察代码及关键依赖版本；使用本地模型时还包含 checkpoint 文件信息。
相同配置复用结果。服务只运行一个 GPU 计算任务，另允许少量排队任务；切换样本时取消旧任务。
取消在阶段或层边界生效，首次模型加载期间需等待加载结束。模型在服务进程内复用，
退出服务会释放显存。用 `Ctrl+C` 退出。

模型 ID（也兼容本地目录）、数据根目录和结果缓存目录可通过 `--model-path` / `--data-root` / `--cache-dir` 设置，例如：

```bash
bash run_observation.sh --model-path llava-hf/llava-onevision-qwen2-0.5b-ov-hf
```

当前适配 LLaVA-OneVision Qwen2（Transformers 5），不支持其他 Video-LLM。

验证核心数学口径和与原生 attention 的一致性：

```bash
python -m unittest discover -s tests -p 'test_observation*.py' -v
```


## KV 压缩前后对照

重启服务、刷新页面，在左侧「观察输入」选择 **KV 压缩前后对照**。设置 FP16-token 等价 memory budget（默认 1024）、recent 帧数（默认 2）、检索帧数上限（默认 64）和段帧数上限（默认 32），再点击「运行压缩对照」。EMA 和 summary 参数沿用左侧输入；默认 summary 策略分段并生成摘要，不受注意力观察的启用复选框影响。`frame_mean_query` 与 `frame_info_nucleus` 在 layer/head 两种粒度下均可通过「评分范围」切换原 Segment 分段评分与逐帧独立评分，默认保留 Segment。

### KV head 检索选帧与层并集对照

勾选「对比各 KV head 独立 Top-K 与实际选帧」并运行压缩对照。在「多问题 · 压缩前后回答」选题，再在对照图中切换层和缓存版本。对于已经采集逐 head 分数的任务，可直接打开观察服务的 `/?retrieval=<任务ID>`，从原始记录查看所有问题和层。

当前 SuPr-KV 默认启用**逐 KV head 独立 token 预算检索**（`retrieval_mode="per_head_budget"`）：每层记录每个 KV head 实际选中的帧 `selected_by_head`、跨 head 并集 `selected_frame_ids`、逐帧存活 token 计数 `head_token_counts` 以及单 head token 预算 `budget_tokens`。对照图直接展示各 KV head 的真实选帧（共选 / 本 head 选中 / 其他 head 选中）、各 head 实际占用 token 数，并区分「单 head 0-bit 淘汰」与「整帧淘汰」。对于不含 `selected_by_head` 的旧版任务，界面和导出脚本自动沿用原共享 Top-K 对比逻辑。

API 在 `POST /api/jobs` 的 `mode="compression"` 下接受布尔参数 `observe_head_retrieval`，默认关闭。启用后，检索阶段的耗时包含采集分数和写盘。每侧每题的 `answers[].head_retrieval` 记录 `kv_heads`、`recent_frame_ids`、`qa_budget_tokens` 和按层排列的 `layer_files`。页面按需读取当前层，也可下载该层 JSON。

要并排查看同一问题的全部层，可用 Matplotlib 导出总览图。每个 KV head 行名后的两个百分比依次为完整 Top-K 重合率和仅评分帧重合率。`--question` 使用本次运行中从 1 开始的问题 ID，`--side` 可选 `before` 或 `after`。默认 PNG 保存在结果目录。

```bash
python -m observation.plot_head_retrieval "results/rvs_observation/<任务ID>/result.json" --question 1 --side before
```

### 压缩设置与对照指标

「Token 删除粒度」选择压缩后使用的流程：

- **逐 KV head（默认）**：`compression_granularity="head"`，每个 KV head 独立划分高低分区，以连续 KV、索引和 head offsets 紧凑存储，支持各 head 保留不同数量的 token。
- **层级共享（原流程）**：`compression_granularity="layer"`，跨 head 平均分数，每层每帧共享 token 索引。

压缩前固定使用未压缩的矩形 KV 基线，所选粒度只作用于压缩后。预算触发、recent 保护、渐进降位和整帧淘汰规则共用原流程。结果缓存按粒度区分；实时进度及最终结果标题显示所选模式。`runs.before/after` 和每个 `timeline` 状态点记录 `compression_enabled`、`compression_granularity`，完整 JSON 可核对实际执行配置。

「Token 评分策略」支持 `frame_info_nucleus`（默认）、`frame_mean_query` 和 `summary`。其中 `frame_mean_query` 使用每帧 RoPE 前 Q 均值计算 softmax 前分数并以均分为高低分区阈值；`frame_info_nucleus` 进一步结合帧内 Q 均值与方差（Tempered Log-MGF $\pi_t$）及 RoPE 前 Value 残差范数计算 Value-Innovation $\psi_t = \pi_t \|v_t - \bar{y}\|_2$，按无超参 Scheffé $L_1$ 均值准则划分高低分区（`method.compression_score="value_innovation_scheffe"`）。
选择「信息核 Value-Innovation」或「帧均值 Query」后，层级共享和逐 KV head 两种粒度均显示「评分范围」开关，默认 **逐帧独立评分**（`scoring_scope="frame"`）：
每帧只对本帧 token 评分，不运行分段器；head 聚合方式仍由所选粒度决定。
切换为 **Segment 分段评分（原流程）**（`scoring_scope="segment"`）后，使用视觉 EMA 和分段帧数确定边界，段内帧 Query 统计对整段 token 评分；层级共享聚合全部 heads，逐 KV head 仅聚合同一 GQA 组的 Q heads。
此时显示「评分批处理帧数 N」，默认 1，可设为任意正整数：累积 N 帧后统一评分、分区和检查预算，
帧间评分仍独立；末尾不足 N 帧会在问答前提交。N 越大，常规评分提交间隔和临时 Q/K/V 工作内存可能增大；预算逐帧检查，达到阈值会提前提交。
实时进度和结果标题显示批处理帧数，结果 JSON 的 `config.frame_score_batch_size` 记录配置，
提交记录的 `scored_frames` 记录实际处理帧数。结果 JSON 的 `config.scoring_scope` 记录 `segment` 或 `frame`。
Segment 模式及 `summary` 评分隐藏 N 设置，服务端按默认 1 归一化。
两种免摘要策略均跳过摘要模型加载、摘要生成和文字 Q 提取，忽略摘要模型配置；对应阶段显示“未启用”。
免摘要策略的 Segment 模式只使用视觉 EMA 与帧数限制，不受摘要上下文容量约束；逐帧模式不使用这些分段参数。
帧级 Q 统计计入临时工作内存，提交后释放，
不计入持久 KV 预算。API `POST /api/jobs` 支持 `scoring_strategy`，配置、提交记录和结果 JSON 记录策略。
评分异常按当前待处理帧全高分保留，OOM 和取消继续传播。两种免摘要策略的空间热图均位于普通观察页。

「码率-失真策略」（API：`rate_policy`）支持 `info_bottleneck`（信息瓶颈下凸包，默认）和 `legacy`（原启发式）。当 `compression_granularity="head"` 且未开启 CPU 卸载时，`info_bottleneck` 利用对角 Fisher 敏感度、层历史 Welford 校准的一阶 Value 创新幅度与前缀惊奇度，在真实槽位释放字节空间构建率失真下凸包（Lower Convex Hull），在全局拉格朗日斜率下联合执行多档跳变降位（如 `16→4`、`8→0`，自动排除极少 token 槽位元数据体积倒增的无效打包），页面自动禁用仅作用于 `legacy` 策略的失真幂次与新颖度截断/幂次输入；当处于 `layer` 粒度或开启 CPU 卸载时自动回退原帧级预算控制，互不干扰。基线侧固定为未压缩且 `rate_policy="legacy"`。

结果包含：

- **显存**：持久 KV 张量字节、编码前缀反量化工作内存（`encoding_prefix_working_bytes`）、编码结束时 `torch.cuda.memory_allocated`、全程 `max_memory_allocated` 分别比较；显示节省量、比例及可拖动的逐帧曲线。负的节省量表示增加。顶部卡片同时报告整帧淘汰数与逐 head 淘汰数（`evicted_head_frames`）以及 `head_bits`（`16/8/4/2/0`）分布。
- **开销**：共 18 个互斥阶段，除原有阶段外新增 `encoding_prefix`（编码前缀反量化与整理）、`budget_planning`（金字塔预算规划）和 `head_budget_update`（逐 head 降位与淘汰融合更新），且 `frame_score_batch_size=1` 单次快速路径同样归入 `segment_commit` 子阶段。CUDA 在边界同步，父阶段扣除子阶段。
- **金字塔参数与调度诊断**：`mode="compression"` 支持透传 `rate_policy`（默认 `"info_bottleneck"`，可选 `"legacy"`）、`qa_budget_tokens`、`qa_decay`（默认 0.9）、`distortion_exponent`（默认 1.25）、`novelty_clamp`（默认 4.0）和 `novelty_power`（默认 1.0），全部进入缓存指纹；`head` 粒度压缩结束后导出 `runs.after.head_rate_diagnostics`，展示各 `(Layer, KV Head)` 的位宽分布、均值新颖度、`r8`、`qa_prob`、`hits`，并在 `info_bottleneck` 策略下额外展示下凸包跳档次数（`hull_skips`）、均值前缀惊奇度（`mean_prefix_surprise`）、均值 Value 能量（`mean_val_energy`）及逐帧 `prefix_surprise` / `val_energy` / `target_bits`，支持下载完整 JSON。
- **每帧缓存状态与长视频增量快照**：支持按层和单个 **KV Head** 查看，区分「低分 token 剪枝」与「单 head 0-bit 淘汰」，并提供当前快照的 **`Layer × KV Head` 金字塔位宽分布矩阵**。当视频超过 64 帧时，后端对 `timeline` 自动启用增量帧状态（`frame_states_delta`，每 32 帧及末尾写入关键帧），避免 $O(T^2 \cdot L \cdot H)$ 的序列化与 JSON 体积膨胀；前端自动透明还原。
- **问答激活同步**：多问题问答将各 `(layer, KV head)` 真实检索激活 `head_activations` 回写至 `record_activation`，与 `StreamingRuntime.ask()` 保持一致。
- **回答**：支持勾选多个标注问题，或输入自定义问题（每行一个），合计 1–32 题。每侧只编码一次视频，在最后一帧后按列表顺序独立回答，共用视频缓存，不带入上一题的回答。通过问题下拉框切换压缩前后回答、命中帧及生成终止原因；参考答案只用于展示，不作为输入。
- **命中折线图**：横轴分别为帧 ID 和 Segment ID，纵轴为问题检索命中次数。灰色虚线表示原精度，青色实线表示压缩缓存。可查看全部问题累计值或单题的 0/1 命中，悬停或键盘聚焦数据点查看数值，并导出当前统计范围的 CSV。跨层检索同一帧每题只计一次，包含 recent 帧；某段任意成员帧命中则该段本题计一次，不将段内帧次数相加。两侧都使用压缩侧实际观察到的分段进行聚合；基线本身仍不执行分段。压缩侧失败时 Segment 统计缺失，已淘汰帧仍保留在帧曲线中。

对照使用**同一份按网页所选 dtype 加载的模型**，先完整运行原精度 缓存基线，再清理缓存并运行压缩路径。两边使用相同帧、初始化提示词、top-k 检索和贪心生成参数；视频编码均使用各自设备驻留的完整 KV 前缀。基线不做 summary、评分、量化或淘汰，仍逐帧编码；压缩路径每帧检查字节预算，达到阈值后压缩并以保留 KV 编码下一帧。实验在最后一张选中帧处提问，输入范围由采样参数决定，不自动以标注问题结束时间截断。

该模式调用实际 `model/suprkv` 压缩算法：RoPE 后 K 按 channel 量化、V 按 token 量化，首次原精度→INT16→INT8，再按预算降位/删除；默认不 offload。勾选「将淘汰帧卸载到 CPU」（API：`offload_enabled=true`）后，整帧淘汰时将剩余压缩 KV 保存到 CPU，并继续参与检索，命中时按层回载；已删除的低分 token 不恢复。CPU 存档不计入设备侧压缩预算，目前没有容量上限，其张量字节单独展示。帧状态显示「CPU 卸载 · 可检索」，结果 JSON 记录 `offloaded_frames`、`offloaded_tensor_bytes`，缓存指纹区分开关。基线始终关闭卸载。结束或取消时恢复 observation 原生前向，原注意力及 segment 观察保持可用。相同 dtype 的任务复用模型，切换 dtype 时先释放旧模型再加载；每次对照的两侧共用同一问答模型。计算任务仍由原服务的单工作线程串行执行。

首次 INT8 压缩在 CUDA kernel 内完成 INT16 code 计算与整数降位，不再分配中间 INT16 缓存；后续降位同时更新 code 与 scale。量化/降位/反量化的变长 token 数与步长使用运行时参数，避免各帧、各层保留长度不同而反复编译。完整压缩 attention 在本模式中仍默认关闭。本次已复现并修复量化和 KV 读取的变长形状编译回归；固定形状预热基准不能反映这项成本，复现方法见 `model/suprkv/README.md` 的变长回放说明。

计时不含模型加载和视频解码，属于单次、基线先执行的配对测量；首次 kernel 初始化会影响耗时。两侧测量前各自清理 allocator 缓存并重置峰值，避免把第一侧的显存峰值带到第二侧。预算过小会在对应侧显示错误；CUDA OOM 直接终止任务，不触发摘要重试，也不伪造节省值。取消任务不发布完整结果。

API 沿用 `POST /api/jobs`，设置 `mode="compression"` 及 `compression_budget_tokens`、`compression_recent_frames`、`compression_topk`、`compression_max_segment_frames`。结果 `compression_experiment` 包含 `runs.before/after`、`memory`、`stages`、逐帧 `timeline` 和提交记录。JSON 导出包含全部口径和配置。缓存指纹包含压缩算法源码及参数，修改量化或策略代码后自动重新计算。
`scoring_strategy` 为 `"frame_info_nucleus"`（默认）或 `"frame_mean_query"` 时，`compression_granularity="layer"` 或 `"head"`（默认）均可传
`scoring_scope="frame"`（默认，逐帧模式）或 `"segment"`（原流程）。逐帧模式可传
`frame_score_batch_size`（正整数，默认 1）；两种模式、不同 `rate_policy` 以及逐帧模式的不同 N 使用不同结果缓存。

压缩参数区的「摘要模型」提供主模型（默认）、LLaVA-OneVision 0.5B、自定义 OneVision 三种选择。
自定义路径支持 Hugging Face ID 或本地目录；API 使用 `summarizer_model_path`，默认 `null`。
普通视频/问题观察不使用该参数，其分段与摘要流程保持原行为。

小模型仅在压缩侧加载，跟随主模型设备和网页所选 dtype，任务结束、失败或取消后释放。
每个任务先执行不含小模型的 baseline，再加载小模型并重置压缩侧 CUDA 峰值。
`runs.after.summarizer_load_seconds` 单列加载耗时，不计入编码/阶段计时，计入任务总时间。
CUDA 分配量及峰值包含压缩侧新增权重；持久 KV 预算不包含模型权重。
小模型空摘要或可恢复错误由主模型重试一次，失败后按原策略全段高分保留；OOM、取消和加载失败不重试。

`schema_version=27` 新增每侧 `model_stats`（实际实例数、总权重、独立模型权重及重试/失败计数）。
`commits[]` 记录自动闭段和末段提交的 `summary`、`summary_source`、`summarizer_error`、
`summary_retried`、`summary_retry_succeeded`、`summary_error`；重试成功也保留首次错误。
`summary_retry_succeeded` 表示重试是否生成非空文本，后续 Query 失败单独体现在 `summary_error`。
页面的「Segment 摘要与实际来源」表显示逐段文本、实际生成模型及重试结果；JSON 导出保存全部字段，页面支持读取缺少这些字段的旧结果。模型配置、摘要后端源码和本地模型文件签名
纳入缓存指纹，切换摘要模型不会复用另一配置的结果。

多问题参数为 `question_indices`（标注问题的零基索引列表，保留提交顺序）和 `custom_questions`（随后回答的自定义问题字符串列表，每题最多 2000 字符）。可传空的 `question_indices` 仅问自定义问题；省略时沿用单个 `question_index`。`schema_version=25` 新增 `compression_experiment.questions`、每侧 `answers` 和 `retrieval_stats`，其中 `frame_hits` 保存每帧累计次数、时间戳和分段，`segment_hits` 保存每段累计次数及成员帧。每题答案带 `question_id`、`question_index`、`hit_frames` 和 `hit_segments`；自定义题的 `question_index=null`。原 `question`、`question_index`、`answer` 字段保留第一题，兼容单题结果读取。所有问题均在编码结束后提出，因此本批命中统计不会追溯影响已经完成的淘汰。

压缩对照的问题勾选列表、回答选择和命中统计选择均显示每题的「数据集时间：start_time–end_time 秒」，直接读取该题原始标注；结果选择使用本次结果中的样本信息。自定义问题显示「无数据集时间」，缺失时间显示「未标注」。该区间是数据集标注时间，实际实验提问时刻仍为最后一张选中帧的时间。


### 每帧缓存状态

压缩对照的「每帧缓存状态」面板与显存曲线的进度滑块联动，默认展示末段提交后的最终状态。可切换压缩前/后及语言模型层：

- 每帧显示剩余/原始 token 数、原精度/8bit/4bit/2bit 分布、删除数、剩余 token 的平均位宽及状态。
- recent 帧标记为保护；未闭合段标记为未闭段；整帧淘汰后仍显示该帧，剩余数为 0；尚未编码的帧显示「未编码」，不作为已删除帧。
- 各层独立分类和压缩。单层视图展示该层各 KV head 的平均 token 数，逐 head 模式下可能为小数；全部层视图再平均各层计数，并展示各层剩余数的最小–最大范围。色条宽度以原始每帧 token 数为分母，灰色部分为删除数。
- 一个 token 位置的 K/V 共同计一次，不按 head 或 K/V 翻倍，sink 不属于视频帧。平均位宽按剩余 token 数加权，不含 scale、offset 和打包填充，不能替代实际显存统计。
- 支持导出当前进度、版本、层选择对应的 CSV。

`schema_version=24` 的 `timeline[].frame_states` 保存独立的纯数值快照：`layer_count`、`tokens_per_frame`、`bit_order=[16,8,4,2]` 及 `frames`；存活帧的 `counts[layer]` 为四档 token 数，淘汰帧为 `counts=null`。未来帧尚不出现在该进度的快照中。状态采集不保留 GPU tensor 引用、不执行 KV offload；采集用时单独记录为 `reporting_seconds`，从两侧 `encoding_seconds/total_seconds` 扣除，也不计入算法各阶段计时。旧结果会因源码指纹变化自动重新计算。

当前快照另提供 `head_counts[layer][head]` 四档整数明细，`counts[layer]` 为各 head 的平均值，`count_unit="mean_tokens_per_kv_head"` 标明口径，`kv_heads[layer]` 记录 head 数。精确压缩收益继续读取实际张量字节，包含逐 head 索引和量化参数的开销。


### Segment 底色与动态状态

逐帧状态表用稳定的 `segment_id` 标注 Segment 编号，同段使用相同淡色底色与左侧色线，相邻段颜色不同。帧被淘汰后仍保留已观察到的 segment 编号；未来帧不提前指定分段。原精度 基线没有运行语义分段，因此显示中性底色与「基线未分段」，不会把它每帧提交的存储编号当作 segment。

- **实时显示**：任务运行期间，`GET /api/jobs/{id}` 的 `compression_live` 返回最新完成帧/末段提交的状态，页面每秒刷新。默认跟随当前计算侧的最新状态；取消「实时跟随」可停留查看已收到的快照，再勾选恢复跟随。快速完成的中间帧可能不被轮询捕获，最终结果仍保存全部状态点。
- **完成后回放**：支持播放/暂停、上一步/下一步、1×/2×/4×速度以及进度滑块；到末尾自动暂停，末尾点击播放从头重播。回放沿用已保存的实际状态，不插值或重新运行模型。状态变化会短暂高亮精度色条。
- 切换输入、新建任务或取消时停止回放计时器。取消/失败保留最后收到的状态并标记为不完整结果，不发布完整 JSON。

服务端的运行任务仅保留一份最新 `compression_live`（`revision`、`side`、`point`），不会在 job 状态中累积全部历史。每帧 `segment_id` 连同状态快照写入最终结果和 CSV；快照采集及进度发布耗时仍归入 `reporting_seconds`，不计入算法开销。

网页 dtype 是每个任务独立的参数，取值为 `float16`、`bfloat16` 或 `float32`，并参与结果缓存指纹；切换精度不会读取另一精度的结果。启动参数 `--dtype` 仅指定网页与省略 dtype 的 API 请求的默认值。`schema_version=26` 记录任务 dtype、压缩结果 `method.dtype`、缓存 `cache_dtype` 及帧状态 `full_precision_dtype`；兼容位宽键 `16` 表示尚未量化的模型精度，FP32 在网页平均位宽中按 32 bit 计算。预算仍使用 FP16-token 等价字节，实际占用按所选 dtype 计量。

## 逐 KV head 的帧预算实验

在主观察页选择「KV 压缩前后对照」，勾选「EgoSchema 逐头帧预算实验」。该实验使用 `data/egoschema/Subset/test-00000-of-00001.parquet` 的公开五选一标注及 `videos/` 中对应的 MP4。可用 `--egoschema-root` 指定数据目录，运行环境需要 pyarrow。主压缩对照仍使用界面所选的 RVS 视频与问题。

默认评估 **16 个视频**，另取 **4 个视频**校准跨视频固定配额。每个视频对应一道 EgoSchema 题。视频按 ID 排序后，以种子 2026 无放回抽样，先分配校准集，其余用于评估。校准数可设为 0，此时比较另外四种策略。页面可选取已运行评估视频的前 N 个重新统计三组图表，并展开视频 ID 核对样本。每个 EgoSchema 视频独立初始化压缩缓存，沿用主任务的帧数、起始时间、FPS、模型精度、压缩与检索设置和回答长度。

- **覆盖率**比较相同历史帧名额下的逐头等额、动态配额和注意力上界。动态配额先在每个 Q head 和问题 token 上对完整 prompt（历史帧、近期帧、sink 与因果问题 token，帧代表项按 `log(token_count)` 加权）做 softmax，再切出历史帧列沿问题 token 与 GQA 组求均值，并跨 KV head 展平取 Top-K。
- **单层交换**以逐头等额为基准，在单层交换最多 4 个历史帧名额。比较正确选项相对最高分错误选项的 log 概率分差变化，页面列出实际可交换的题数。
- **端到端问答**按贪心生成的选项字母统计正确数、评估题数和准确率。无法解析的回答计错。逐题明细包含五个选项、标准答案、各策略的生成回答和逐层配额。

原始结果写入任务 `result.json` 的 `compression_experiment.runs.after.head_budget`，其中 `policy_summary` 汇总整批评估题。任务的缓存标识包含 EgoSchema 标注、抽样视频及运行设置。主压缩对照的耗时和显存数据在逐头帧预算实验开始前记录。

### 独立 EgoSchema 五选一报告

已生成的 EgoSchema 报告仍可通过 `/head-budget/` 或 `results/head_budget_observation/index.html` 查看，服务选项 `--head-budget-dir` 指定这份独立报告的位置。

报告顶部的「参与统计的评估视频数」可选 1 至本次评估总数。按运行配置中的固定抽样顺序取前 N 个评估视频，三组汇总和逐题下拉框使用同一批样本。4 个校准视频（默认值）单独计数；选 1 个评估视频时只显示实测值。更大规模的运行可用 `--videos N --calibration M --output 新目录` 指定评估数和校准数。

在项目根目录、已有模型权重和 EgoSchema 视频的 CUDA 环境中执行：

```bash
python -m observation.head_budget --device cuda:0 --scoring-strategy frame_info_nucleus --scoring-scope frame --rate-policy info_bottleneck
python -m observation.plot_head_budget results/head_budget_observation
```

第一条命令顺序运行校准、评估、绘图。完整视频写完后原子保存，中断后可用相同参数续跑。第二条命令只读取保存的实测数据并重新出图。其他样本量、配额或种子使用独立的 `--output` 目录。公开标签来自 `data/egoschema/Subset/test-00000-of-00001.parquet`，按视频 ID 排序后以固定种子抽样。默认 4 个视频用于估计固定配额，另 16 个视频各一道五选一题用于评估。

- **候选和分数**　OneVision 7B 默认使用 SuPr-KV 的 `head + frame_mean_query + frame + legacy` 压缩配置（可通过 `--scoring-strategy`、`--scoring-scope`、`--rate-policy` 切换 `frame_info_nucleus` 与 `info_bottleneck`）。以 0.5 FPS 采样完整视频，持久缓存预算 8192，每个 head 保留 2 个近期帧。对每个 Q head 和问题 token，分别计算历史帧代表向量、近期帧代表向量（两者均加 `log(token_count)` 权重）、按前缀长度重定位的 sink token 以及因果可见问题 token 的缩放点积并做完整 prompt softmax；随后切出历史帧概率列，沿问题 token 与同一 KV head 对应的 GQA Q heads 求均值。默认每层 4 个 KV head、每 head 平均 30 个历史名额，展平后的总额为 120。每个被选的 head 只读自己对应的帧，按时间顺序重建该 head 的 RoPE 坐标。所有策略均使用足以容纳可能最长 head 的问答窗口。
- **注意力覆盖**　对同一个压缩快照执行一次全候选检索前向。逐层读取实际重定位后的 K 和因果可见的问题 K，以相同的 Q、位置和 `1/sqrt(d)` 计算 token softmax，然后按帧求和、平均问题 token 和 GQA 组。记录历史总质量、按检索概率排序的累积覆盖率，以及均匀配额的下一帧占全部注意力的比例。额外在同一次前向中比较相同名额的等额、动态和真实注意力上界；该上界只衡量可覆盖的历史注意力。
- **单层配额交换**　从逐头等额的实际检索缓存出发，在第 6、13、20 层分别单独交换 4 个名额。遍历有方向的 head 对，选择“接收方候补帧概率之和减去转出方末尾帧概率之和”最大的方向，并与反向和其余方向中固定种子抽取的一对比较。其余层精确复用该题等额选帧；每次重新执行含选项的完整问答提示前向。效应量为正确选项相对最强错误选项的 log 概率差相对于等额的变化。模型隐状态保持 FP16，五个选项的输出投影与 log-softmax 使用 FP32，以分辨微小变化。
- **端到端对比**　分别运行原版共享（原始检索分数）、概率共享（完整 prompt softmax 切出历史列并在各 head 间取均值后共享帧）、逐头等额、完整 prompt softmax 后切出历史列展平的动态配额、按独立校准视频平均占比得到的逐层固定配额。每个策略独立执行所有层的检索和贪心回答，最多生成 16 个 token。报告生成答案准确率、分差和每题所有层合计的视觉 head-token 数（包含近期帧）。由于 sink、近期帧与因果问题参与同一 softmax 分母，各 head 的历史概率行和自动反映其对历史的总关注度。用固定配额对照检验逐题动态分配的额外价值。
- **统计口径**　配对自助区间按视频重采样 5,000 次。跨交换层汇总时，先在视频内求均值。逐层或逐 head 的重复观测共享视频和问题，每个视频在置信区间中只计一次。
