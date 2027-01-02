# DiP-KV Observation Verification Experiment Design Specification

> **Document Purpose**: Actionable experimental protocol, mathematical definitions, qualitative figure-data specs, codebase reuse guide, and standardized output schema for implementing and running all verification experiments backing **Section 3 (Observations)** and **Figure 2 (`fig:observations`)** of `icml2027/paper.tex`.
> **Target Consumer**: Downstream coding agent implementing the reproducible measurement & visualization pipeline inside `icml2027/code/ReKV/`.
> **Primary Manuscript Anchor**: `icml2027/paper.tex` (`\section{Observations}`, lines 150–191; `\section{Methodology}`, Sections 4.1–4.4) and `icml2027/figures/observations.pdf` (`ccfa-workfiles/figures/observations/source/build_observations.py`).

---

## 1. Scope & Claim-to-Evidence Traceability Matrix

Every `\texttt{[TBD]}` placeholder in `icml2027/paper.tex` Section 3 and every panel/sub-plot in Figure 2 (`observations.pdf`) maps to an explicit quantitative metric or real-data visualization below. **No placeholder may be filled by approximation, synthetic data, or truncated proxy models.**

| Obs. | Paper Anchor & Claim | Paper `[TBD]` ID | Figure 2 Visual Element | Exact Metric / Artifact Required |
| :--- | :--- | :--- | :--- | :--- |
| **Obs. 1** (`sec:obs-intra`) | Intra-frame self-information $\psi_i = \pi_i \|v_i - \bar{v}_\pi\|_2$ suppresses homogeneous zero-innovation sinks and preserves QA-attended evidence without external prompts or future queries. | **`TBD_1a`** (`line 172`: retains `[TBD]` of QA-attended evidence mass)<br>**`TBD_1b`** (`line 172`: pruning `[TBD]` of redundant low-innovation tokens) | **Panel (a)**: 4 aligned $14{\times}14$ patch-grid overlays on a real RVS frame $f_t$ (`QA Target`, `Value Norm \|\|v_i\|\| Only`, `Self-Attn Prior \pi_i Only`, `Self-Info \psi_i > \bar{\psi}`) + bottom 2-column bar chart (`QA Evidence Recall` vs. `Uniform Sink Leakage`). | 1. Within-frame post-hoc QA attention recall $\mathrm{QA\text{-}Recall}(s,\mathcal{M})$<br>2. Prune rate $1 - |\mathcal{I}_s^+|/N$<br>3. Objective `Uniform Sink Leakage` across `\|\|v_i\|\|`, `Prior \pi_i`, `Self \psi_i` (native threshold & matched-budget)<br>4. Value-deviation diagnostic $(\pi_i, \|v_i - \bar{v}_\pi\|_2)$ & output error $\|\hat{y}_{\mathcal{M}} - y_q\|_2 / \|y_q\|_2$<br>5. Real RGB frame $14{\times}14$ overlay pack |
| **Obs. 2** (`sec:obs-head-spatial`) | Intra-layer GQA KV heads exhibit distinct visual selectivity (objects/text, actor/action, scene layout) and heterogeneous spatial sparsity; regions treated as low-innovation by compact heads serve as structural context in layout heads, while layer-shared masks blur focus and drop localized peaks. | **`TBD_2a`** (`line 177`: pairwise Jaccard IoU averages `[TBD]`)<br>**`TBD_2b`** (`line 177`: per-head retained token ratios span `[TBD]`) | **Panel (b)**: 4 aligned $14{\times}14$ overlays on the same frame $f_t$ at layer $\ell^\star$ (`KV Head 1`, `KV Head 2`, `KV Head 3`, `Layer-Shared Avg. Mask`) + bottom $4{\times}4$ `Inter-Head Mask IoU` matrix + `Nucleus Size \|\mathcal{I}_s^+\|/N` bar chart. | 1. Pairwise intra-layer KV-head spatial mask IoU (overall mean $\pm$ std, per-layer profile, $4{\times}4$ mean matrix)<br>2. Per-head nucleus ratio $|\mathcal{I}_{f,\ell,h}^+|/N$ distribution & intra-layer min–max / IQR span<br>3. Layer-union coverage vs. single-head coverage (complementarity check)<br>4. Layer-shared avg. mask (`headwise=False`) peak recall loss on sparse heads & low-innovation padding rate<br>5. Pre-projection Value RMS disparity across intra-layer heads vs. $\omega_{\ell,h}$-calibrated scale<br>6. Real RGB frame $14{\times}14$ per-head overlay pack |
| **Obs. 3A** (`sec:obs-head-temporal`) | Intra-layer head specialization extends temporally: at query arrival $t_q$, KV heads select different historical frames, and spatially compact heads pack more frames within the same surviving-token budget. | **`TBD_3a`** (`line 187`: mean inter-head top-$K$ overlap reaching only `[TBD]`) | **Panel (c) Top**: Per-head historical frame selection matrix (`Shared`, `H0..H3` $\times$ sampled causal frames $f_1\dots f_T$) + per-head packed frame count under equal surviving-token budget $B_{\text{hist}}$. | 1. Mean pairwise inter-head top-$K$ historical frame overlap (Overlap@$K$ & Jaccard IoU) at $K \in \{8, 16, 32, 64\}$ under both exact post-hoc QA frame attention $M^{(\ell,h)}_q(f)$ and DiP-KV summary score $\bar{z}_s$<br>2. Head-vs-shared consensus overlap<br>3. Sparsity-driven horizon expansion: packed historical frames $|\mathcal{F}_{\text{sel}}(\ell,h)|$ under equal token budget $B_{\text{hist}} = (K-R)N$<br>4. Real query frame-selection matrix |
| **Obs. 3B** (`sec:obs-head-temporal`) | Across sequential streaming questions, retrieved historical frames exhibit short-term temporal re-activation locality within ongoing activity/dialogue windows before decaying smoothly after topic shifts. | **`TBD_3b`** (`line 190`: re-activate previously retrieved frames at `[TBD]` the memoryless rate) | **Panel (c) Bottom**: Left = multi-query frame activation raster (`q_1, q_2, q_3` in local window $\Delta t$ vs. topic-shift `q_4`); Right = empirical `Re-Act. Prob.` vs. lag ($\Delta k$ / $\Delta t$) curve with `Memoryless`, `No Decay (Lock)`, and fitted `Decay ∝ γ^Δk`. | 1. Empirical conditional re-activation probability $P_{\text{react}}$ binned by query step lag $\Delta k$ and wall-clock lag $\Delta t$<br>2. Exact hypergeometric memoryless null baseline $P_{\text{mem}}$<br>3. Local-window re-activation lift ratio $\mathrm{Lift}(\Delta t \le \Delta t_{\text{local}})$ (reported as $X.X\times$)<br>4. Same-event vs. topic-shift re-activation breakdown<br>5. Exponential decay fit $P_\infty + A \gamma^{\Delta k}$ ($\hat{\gamma}$, $R^2$) & 95% bootstrap CI<br>6. Real multi-query activation raster & curve data |

---

## 2. Shared Backbone, Dataset Cohort, and Causal Protocol

### 2.1 Frozen Backbone & Geometry (Fixed Exact Configuration)
- **Checkpoint**: `llava-hf/llava-onevision-qwen2-7b-ov-hf` (`LLaVA-OneVision-7B`, Qwen2 decoder, `dtype=float16`, `attn_implementation='sdpa'`, `eval()`, `torch.inference_mode()`).
- **Verified Architectural Constants** (asserted at runtime):
  - Decoder layers: $L = 28$
  - Query heads: $H_q = 28$; GQA KV heads: $H_{\text{kv}} = 4$; group size $G = H_q / H_{\text{kv}} = 7$; head dim $d = 128$
  - Spatial visual tokens per frame: $N = 14 \times 14 = 196$ ($384 \times 384$ direct resize, no center crop/padding; SigLIP $27 \times 27$ patches bilinearly pooled via `align_corners=False` to $14 \times 14$, mapped back to source RGB via `observation/spatial.py:video_token_layout`).
- **System Prefix**: Reuse exact `INIT_PROMPT` and `question_inputs(tokenizer, question)` from `observation/engine.py`.

### 2.2 Dataset & Cohort Design (`RVS`: `RVS-Ego` + `RVS-Movie`)
- **Loader**: Reuse `observation/data.py:RVSDataset` (`ego/ego4d_oe.json` and `movie/movienet_oe.json`) and `video_qa/sampling.py` (`sampled_frames`, `stream_prefix_length`) at **`sample_fps = 0.5`** (matching `paper.tex` Section 5.1 and `ReKVStreamVQA`).
- **Streaming Causal Traversal**: Strictly follow `video_qa/flows.py:StreamVQA`:
  - Questions `record['conversations']` within each video are validated to have finite, nonnegative, chronologically ordered `end_time`.
  - For question $q_m$ with cutoff $t_{q_m} = \text{end\_time}_m$, only causally arrived frames $f \in \{0, \dots, \text{end\_index}_m - 1\}$ where `end_index_m = stream_prefix_length(sample, t_{q_m} * sample_fps)` are visible.
- **Cohort Strategy** (explicitly log exact video/frame/question counts in `summary.json`):
  - **Full-Split Primary Target (Preferred for Publication `[TBD]`)**: Run across **all** multi-question videos in `RVS-Ego` and `RVS-Movie` (excluding videos with $< 2$ valid questions only for Obs. 3B sequential lag stats, while retaining them for Obs. 1, 2, 3A).
  - **Stratified Pilot Cohort (Optional Fast Pass if GPU-Constrained, Must Be Explicitly Flagged)**: Fixed-seed stratified sample of e.g. 20 `RVS-Ego` + 20 `RVS-Movie` videos ($\ge 4$ questions per video, spanning short/medium/long durations). Never silently substitute a pilot subset for full-split numbers without disclosing exact `(N_videos, N_frames, N_questions)`.
- **Long-Video Context Guardrail**: In uncompressed full-prefill reference auditing, if a very long video exceeds single-GPU FP16 context memory, do **not** drop future causality or randomly subsample frames; instead, either use causal sliding-window encoding matching ReKV's uncompressed CPU-archived prefix (retrieving exact uncompressed prefill states) or log the exact maximum causal prefix length and report how many videos/questions were evaluated under exact full causal prefill.

### 2.3 Strict Causality & Offline Reference Audit Protocol
1. **Online Causal Encoding Pass (No Future Questions Disclosed)**:
   - Prefill `INIT_PROMPT` followed causally by sampled video frames $f_0, f_1, \dots, f_{T-1}$.
   - Hook `q_proj`, `k_proj`, `v_proj` **pre-RoPE** outputs on every layer $\ell \in [0, L-1]$ (reusing `observation/segments.py:capture_token_states` or `model/suprkv/segments.py:frame_query_stats`) to compute per-frame:
     - Query spatial mean & variance: `q_mean[f]` $\in \mathbb{R}^{H_q \times d}$, `q_var[f]` $\in \mathbb{R}_{\ge 0}^{H_q \times d}$ (FP32)
     - Pre-RoPE Keys: $K^{\text{pre}}_{f,\ell} \in \mathbb{R}^{H_{\text{kv}} \times N \times d}$
     - Values: $V_{f,\ell} \in \mathbb{R}^{H_{\text{kv}} \times N \times d}$
   - Never expose any question token during this encoding pass.
2. **Offline Post-Hoc Question-to-Video Reference Pass (Audit Only)**:
   - At each question cutoff $t_{q_m}$, attach the question suffix `question_inputs(tokenizer, q_m)` to the **uncompressed** causal KV cache prefix $\mathcal{S} \cup \{f_0, \dots, f_{T_m - 1}\}$ (using a temporary prefix view / rewind so answering $q_m$ never mutates the video KV cache for subsequent frames or questions, matching `observation/head_budget.py:rewind`).
   - Extract exact post-RoPE causal softmax attention weights from question tokens $\mathcal{Q}_m$ (excluding trailing `<|im_end|><|im_start|>assistant\n` chat template tokens or reporting both content-only and full-suffix; **primary = question content tokens $\mathcal{Q}_m$**) to every visual token $(f, i)$ across all $H_q$ query heads.
   - Aggregate per GQA KV head $h \in [H_{\text{kv}}]$ (averaging over $g \in \mathcal{G}_h$ and $q \in \mathcal{Q}_m$):
     $$a^{(\ell,h)}_{q_m}(f, i) = \frac{1}{|\mathcal{Q}_m|\, G}\sum_{u \in \mathcal{Q}_m}\sum_{g \in \mathcal{G}_h} \alpha^{(\ell,g)}_{u \to (f,i)}, \qquad M^{(\ell,h)}_{q_m}(f) = \sum_{i=1}^N a^{(\ell,h)}_{q_m}(f, i).$$
   - Keep visual token mass separate from sink/prompt/self-question mass (never re-normalize across sinks when measuring raw visual mass; within-frame conditional distribution is explicitly defined as $\tilde{a}_{q_m, s}(i) = a^{(\ell,h)}_{q_m}(f, i) / M^{(\ell,h)}_{q_m}(f)$ for $M^{(\ell,h)}_{q_m}(f) > 0$).

---

## 3. Observation 1: Intra-Frame Self-Information Suppresses Homogeneous Sinks

### 3.1 Exact Intra-Frame Scoring & Mask Definitions
For each slot $s = (f, \ell, h)$, compute exact DiP-KV Stage-1 quantities matching `model/suprkv/segments.py:frame_info_nucleus_scores` and `compute_info_nucleus_mask` (all in FP32):
1. **GQA Law-of-Total-Variance Query Moments** over $\mathcal{G}_h$:
   $$\hat{q}_s = \frac{1}{G}\sum_{g \in \mathcal{G}_h} \mu_q^{(g)}, \qquad \hat{\sigma}_{q,s}^2 = \frac{1}{G}\sum_{g \in \mathcal{G}_h} \sigma_q^{2(g)} + \frac{1}{G}\sum_{g \in \mathcal{G}_h} (\mu_q^{(g)} - \hat{q}_s)^{\odot 2}.$$
2. **Mean-Centered Keys & Tempered Log-MGF Prior $\pi$**:
   $$\tilde{k}_i = k^{\text{pre}}_i - \frac{1}{N}\sum_{j=1}^N k^{\text{pre}}_j, \qquad m_i = \frac{\tilde{k}_i^\top \hat{q}_s}{\sqrt{d}}, \qquad \varsigma_i^2 = \frac{(\tilde{k}_i^{\odot 2})^\top \hat{\sigma}_{q,s}^2}{d},$$
   $$T = \sqrt{1 + \frac{1}{N}\sum_{j=1}^N (m_j^2 + \varsigma_j^2)}, \qquad \ell_i = \frac{m_i}{T} + \frac{1}{2}\log\!\left(1 + \frac{\varsigma_i^2}{T^2}\right), \qquad \pi_i = \frac{\exp(\ell_i)}{\sum_{j=1}^N \exp(\ell_j)}.$$
3. **Expected Output & Value Innovation $\psi$**:
   $$\bar{v}_\pi = \sum_{j=1}^N \pi_j v_j, \qquad \Delta v_i = \|v_i - \bar{v}_\pi\|_2, \qquad \psi_i = \pi_i \Delta v_i, \qquad \bar{\psi} = \frac{1}{N}\sum_{j=1}^N \psi_j.$$
4. **Variational Information Nucleus**:
   $$\mathcal{I}_s^+ = \{i \in [N] : \psi_i > \bar{\psi}\} \quad (\text{1-token tie-breaker } \{0\} \text{ if } \max_i \psi_i \le \bar{\psi}(1 + 10^{-6})).$$

### 3.2 Compared Intra-Frame Proxies (Fair Dual-Regime Comparison)
Evaluate all three proxies on the exact same slots $(f, \ell, h)$:
1. **`vnorm`**: $s_i^{\text{vnorm}} = \|v_i\|_2$
2. **`prior`**: $s_i^{\text{prior}} = \pi_i$
3. **`self_info` (Ours)**: $s_i^{\text{self}} = \psi_i = \pi_i \|v_i - \bar{v}_\pi\|_2$
4. **`random_null`** (analytical sanity baseline): uniform random subset of size $n_s = |\mathcal{I}_s^+|$.

Report metrics under **two selection regimes**:
- **Regime A (Matched-Budget — Primary for Bar Comparison in Fig. 2a)**: For each slot $s$, let $n_s = |\mathcal{I}_s^+|$ be the exact nucleus size chosen parameter-free by `self_info`. Select the exact top-$n_s$ tokens for `vnorm` and `prior`. This isolates ranking quality from retention-rate differences.
- **Regime B (Native Mean Threshold)**: Retain $\{i : s_i > \bar{s}\}$ for each proxy independently, reporting both keep ratio and recall/leakage.

### 3.3 Quantitative Metrics (Filling `TBD_1a`, `TBD_1b`, and Fig. 2a Bars)
Evaluate QA-referenced metrics on **QA-relevant frames** for each question $q_m$:
- Primary frame set: frames inside the RVS ground-truth evidence interval $f \in [\text{start\_time}_m, \text{end\_time}_m]$ (fallback / secondary check: top-$K_{\text{audit}}{=}8$ frames ranked by post-hoc $M^{(\ell,h)}_{q_m}(f)$). Report both!

1. **Pruned Low-Innovation Token Ratio (`TBD_1b`)**:
   $$\mathrm{PruneRate} = \mathbb{E}_{f,\ell,h}\!\left[1 - \frac{|\mathcal{I}_{f,\ell,h}^+|}{N}\right].$$
2. **QA-Attended Evidence Recall (`TBD_1a` & Fig. 2a Left Bar: `QA Evidence Recall`)**:
   $$\mathrm{QA\text{-}Recall}(q_m, f, \ell, h; \mathcal{M}) = \sum_{i \in \mathcal{M}} \tilde{a}_{q_m, f, \ell, h}(i),$$
   along with **Recall-to-Keep Enrichment Ratio** $\mathrm{QA\text{-}Recall} / (|\mathcal{M}|/N)$ (where `random_null` $= 1.00\times$).
3. **Objective Uniform / Homogeneous Sink Leakage (Fig. 2a Right Bar: `Uniform Sink Leakage`)**:
   Define the **zero-innovation homogeneous sink set** $\mathcal{S}^{\text{sink}}_s \subset [N]$ **without manual annotations**, and report both operational definitions to ensure robustness:
   - **Primary (`sink_low_dev_and_low_qa`)**: Tokens whose Value deviation is in the bottom 50% of the frame ($\Delta v_i \le \mathrm{median}_j \Delta v_j$) **and** whose post-hoc QA mass is below uniform ($\tilde{a}_{q,s}(i) < 1/N$).
     $$\mathrm{SinkLeak}_{\text{token}}(s; \mathcal{M}) = \frac{|\mathcal{M} \cap \mathcal{S}^{\text{sink}}_s|}{|\mathcal{M}|}, \qquad \mathrm{SinkLeak}_{\text{mass}}(s; \mathcal{M}) = \frac{\sum_{i \in \mathcal{M} \cap \mathcal{S}^{\text{sink}}_s} \pi_i}{\sum_{i \in \mathcal{M}} \pi_i}.$$
   - **Secondary RGB-Texture Cross-Check (`sink_uniform_rgb`)**: Map each $14{\times}14$ cell to source RGB pixels via `spatial.py:video_token_layout`; mark low-texture homogeneous patches whose RGB pixel variance (or Sobel gradient energy) is in the bottom quartile of the frame **or** lie on the outer 1-token spatial border (`row in {0, 13} or col in {0, 13}`), and compute the fraction of selected tokens landing in low-QA uniform/border patches.
4. **Mechanism Diagnostic — High-$\pi$ Sink Value Collapse & Output Fidelity**:
   - Partition tokens into top-10% $\pi_i$ with low QA mass (sink candidates) vs. top-10% $\pi_i$ with high QA mass (target candidates); compare median normalized Value deviation $\Delta v_i / \overline{\Delta v}$ (verifying homogeneous sinks have Values collapsed near $\bar{v}_\pi$).
   - Measure relative post-hoc QA attention output error on retained subset $\mathcal{M}$:
     $$e_{\text{out}}(q_m, s; \mathcal{M}) = \frac{\|\hat{y}_{q_m, s, \mathcal{M}} - y_{q_m, s}\|_2}{\|y_{q_m, s}\|_2}, \quad \hat{y}_{q_m, s, \mathcal{M}} = \frac{\sum_{i \in \mathcal{M}} \tilde{a}_{q_m,s}(i)\, v_i}{\sum_{i \in \mathcal{M}} \tilde{a}_{q_m,s}(i)}.$$

### 3.4 Figure 2(a) Real-Frame Visualization Specification
- **Automated Frame & Layer Selection Criteria** (pick a single crisp real frame $f_t$ and mid-to-late layer $\ell^\star \in [10, 22]$ shared with Fig. 2b):
  1. $f_t$ lies inside a question's ground-truth `[start_time, end_time]` interval on RVS-Ego (preferred for clear hand-object-desk egocentric scenes) or RVS-Movie.
  2. At $(f_t, \ell^\star)$, `self_info` beats `vnorm` on `QA-Recall` by $\ge 15\%$ and reduces `Uniform Sink Leakage` relative to `prior` by $\ge 30\%$ under matched budget.
  3. Simultaneously satisfies the Fig. 2b inter-head diversity criterion below (so Fig. 2a and Fig. 2b inspect the **exact same frame $f_t$**!).
- **Required Exported Visual Assets**:
  - Original RGB frame $f_t$ + 4 aligned $14{\times}14$ patch-grid overlay PNGs (using exact `spatial.py` cell boxes): (1) Post-hoc QA attention contour `Frame f_t & QA Target`, (2) `Value Norm ||v_i|| Only` (matched budget), (3) `Self-Attn Prior \pi_i Only` (matched budget), (4) `Self-Info \psi_i > \bar{\psi}` (dimming pruned complement $\mathcal{I}_s^-$).
  - Bar chart JSON/CSV (`obs1_bars.json`): mean, std, and 95% CI of `QA Evidence Recall` and `Uniform Sink Leakage` for `||v_i||`, `Prior \pi_i`, `Self \psi_i`.

---

## 4. Observation 2: Visual Functional Specialization Across Intra-Layer Attention Heads

### 4.1 Per-Head vs. Layer-Shared Partitioning
For every frame $f$ and layer $\ell$:
- **Per-KV-Head Nuclei**: $\mathcal{I}_{f,\ell,h}^+ = \{i : \psi_{f,\ell,h,i} > \bar{\psi}_{f,\ell,h}\}$ for $h \in \{0, 1, 2, 3\}$ (`headwise=True`).
- **Layer-Shared Average Mask**: Compute normalized layer-averaged score $\psi^{\text{shared}}_{f,\ell,i}$ using `model/suprkv/segments.py:frame_info_nucleus_scores(..., headwise=False)` (normalizing each head by its $\pi$-weighted RMS Value dispersion before averaging across $h$), and threshold at frame mean:
  $$\mathcal{I}^{\text{shared}}_{f,\ell} = \{i \in [N] : \psi^{\text{shared}}_{f,\ell,i} > \bar{\psi}^{\text{shared}}_{f,\ell}\}.$$

### 4.2 Quantitative Metrics (Filling `TBD_2a`, `TBD_2b`, and Fig. 2b)
1. **Pairwise Inter-Head Spatial Mask IoU (`TBD_2a` & Fig. 2b Left $4{\times}4$ Matrix)**:
   $$\mathrm{IoU}_{f,\ell}(h_1, h_2) = \frac{|\mathcal{I}_{f,\ell,h_1}^+ \cap \mathcal{I}_{f,\ell,h_2}^+|}{|\mathcal{I}_{f,\ell,h_1}^+ \cup \mathcal{I}_{f,\ell,h_2}^+|}, \qquad \overline{\mathrm{IoU}} = \mathbb{E}_{f, \ell, h_1 < h_2}\big[\mathrm{IoU}_{f,\ell}(h_1, h_2)\big].$$
   Export:
   - Global scalar mean $\pm$ std across all $(f, \ell)$ and 6 unordered head pairs (`TBD_2a`);
   - Per-layer curve $\overline{\mathrm{IoU}}_\ell$ for $\ell = 0, \dots, 27$;
   - Symmetric $4 \times 4$ mean IoU matrix (both global across layers and at showcase layer $\ell^\star$).
2. **Per-Head Retained Token Ratio Spread (`TBD_2b` & Fig. 2b Right Bar Chart)**:
   Let $r_{f,\ell,h} = |\mathcal{I}_{f,\ell,h}^+| / N$ and $\bar{r}_{\ell,h} = \mathbb{E}_f[r_{f,\ell,h}]$.
   Export:
   - Full range $[\min_{\ell,h} \bar{r}_{\ell,h},\, \max_{\ell,h} \bar{r}_{\ell,h}]$ and 5th–95th percentile range across all $L \times H_{\text{kv}} = 112$ heads (giving exact `[TBD_2b]`, e.g., `17%--48%`);
   - Mean intra-layer spread $\mathbb{E}_{f,\ell}[\max_h r_{f,\ell,h} - \min_h r_{f,\ell,h}]$;
   - Exact per-head bars $r_{f_t,\ell^\star,0..3}$ at showcase $(f_t, \ell^\star)$ and layer-mean $\bar{r}_{\ell^\star, 0..3}$.
3. **Inter-Head Complementarity & Layer-Shared Mask Failure Audit**:
   - **Layer-Union Coverage vs. Mean Single-Head Coverage**:
     $$C_{\text{union}}(f,\ell) = \frac{|\bigcup_{h=0}^{H_{\text{kv}}-1} \mathcal{I}_{f,\ell,h}^+|}{N} \quad \text{vs.} \quad C_{\text{single}}(f,\ell) = \frac{1}{H_{\text{kv}}}\sum_{h=0}^{H_{\text{kv}}-1} r_{f,\ell,h}.$$
     Also report **head-exclusive token fraction**: fraction of tokens retained by exactly 1 KV head in layer $\ell$, confirming that regions dropped as low-innovation by one head are actively preserved by sibling heads.
   - **Layer-Shared Avg. Mask Degradation (quantifying Fig. 2b Card 4)**:
     - **Sparse-Head Peak Drop Rate**: For the sparsest head $h_{\min} = \arg\min_h r_{f,\ell,h}$ in each layer, compute fraction of its nucleus innovation mass lost under $\mathcal{I}^{\text{shared}}_{f,\ell}$:
       $$\mathrm{DropLoss}(f,\ell,h_{\min}) = \frac{\sum_{i \in \mathcal{I}_{f,\ell,h_{\min}}^+ \setminus \mathcal{I}^{\text{shared}}_{f,\ell}} \psi_{f,\ell,h_{\min},i}}{\sum_{i \in \mathcal{I}_{f,\ell,h_{\min}}^+} \psi_{f,\ell,h_{\min},i}}.$$
     - **Low-Innovation Padding Rate**: Fraction of tokens in $\mathcal{I}^{\text{shared}}_{f,\ell}$ that fall outside head $h$'s own nucleus: $|\mathcal{I}^{\text{shared}}_{f,\ell} \setminus \mathcal{I}_{f,\ell,h}^+| / |\mathcal{I}^{\text{shared}}_{f,\ell}|$, plus their mean normalized innovation $\psi_i / \bar{\psi}$ inside head $h$.
     - **Output Reconstruction Error**: Compare Proposition 4.1 normalized output error $\|\hat{y}_{\mathcal{I}} - \bar{v}_\pi\|_2 / \|\bar{v}_\pi\|_2$ of head-wise $\mathcal{I}_{f,\ell,h}^+$ vs. $\mathcal{I}^{\text{shared}}_{f,\ell}$ (at matched per-layer total tokens).
4. **Pre-Projection Value Scale Disparity Audit** (backing `paper.tex` line 179):
   - For each layer $\ell$, compute $\mathrm{RMS}(V_{\ell,h})$ across tokens/frames and the frozen output-projection RMS norm $\omega_{\ell,h} = \|W_O^{(\ell,\mathcal{G}_h)}\|_F / \sqrt{D_{\text{out}}}$; report mean intra-layer max/min ratio $\max_h \mathrm{RMS}(V_{\ell,h}) / \min_h \mathrm{RMS}(V_{\ell,h})$ before vs. after $\omega_{\ell,h}$-calibration.

### 4.3 Figure 2(b) Real-Frame Visualization Specification
- **Automated Showcase Layer/Frame Selection** (jointly with Fig. 2a on the same frame $f_t$):
  - Maximize joint score combining low mean pairwise IoU ($< 0.30$), wide per-head nucleus spread ($\max_h r - \min_h r \ge 0.18$, e.g., one compact head $\le 22\%$ and one broad layout head $\ge 38\%$), and nonzero localized drops under `Layer-Shared Avg. Mask` ($\mathrm{DropLoss} \ge 0.25$).
- **Required Exported Visual Assets**:
  - 4 aligned $14{\times}14$ RGB overlays on $(f_t, \ell^\star)$: the 3 most distinct KV heads (sorted from sparsest to broadest, printing exact `% kept`) + `Layer-Shared Avg. Mask` (with red `x` markers on dropped sparse-head tokens and red tint on low-innovation padded tokens).
  - Exact $4 \times 4$ IoU matrix (`obs2_iou_matrix.json`) and 4-bar nucleus ratio vector (`obs2_nucleus_ratios.json`).

---

## 5. Observation 3: Head Specialization Extends to Query-Time Retrieval with Local Re-Activation

### 5.1 Part 3A — Head-Specific Historical Frame Selection (`TBD_3a` & Fig. 2c Top)
For each chronologically arriving question $q_m$ (with causal frames $0 \dots T_m - 1$, protected recent frames $\mathcal{R}_{t_{q_m}} = \{T_m - R, \dots, T_m - 1\}$ with $R = 2$, and historical candidate pool $\mathcal{H}_{t_{q_m}} = \{0, \dots, T_m - R - 1\}$ where $F_{\text{alive}} = |\mathcal{H}_{t_{q_m}}| > K$):
- Compute each KV head $h$'s historical frame ranking under **two scoring views**:
  1. **Exact Post-Hoc QA Frame Attention (Primary Observation Reference)**: $M^{(\ell,h)}_{q_m}(f) = \sum_{i=1}^N a^{(\ell,h)}_{q_m}(f, i)$ for $f \in \mathcal{H}_{t_{q_m}}$.
  2. **DiP-KV Online Summary Key Score (Method Alignment Audit)**: Mean RoPE-aligned dot-product score $\bar{z}_{f,\ell,h}$ over $\mathcal{G}_h$ and query tokens (matching `paper.tex` Section 4.4 and `observation/plot_head_retrieval.py`).
- Let $\mathcal{T}^{(\ell,h)}_{q_m}(K) \subset \mathcal{H}_{t_{q_m}}$ be head $h$'s top-$K$ historical frames, and $\mathcal{T}^{\text{shared}}_{q_m,\ell}(K)$ be the top-$K$ set ranked by layer-averaged frame scores $\frac{1}{H_{\text{kv}}}\sum_h M^{(\ell,h)}_{q_m}(f)$.

**Metrics to Compute**:
1. **Mean Pairwise Inter-Head Top-$K$ Overlap (`TBD_3a`)**:
   $$\mathrm{Overlap}@K_{q_m,\ell}(h_1, h_2) = \frac{|\mathcal{T}_{h_1}(K) \cap \mathcal{T}_{h_2}(K)|}{K}, \qquad \mathrm{Jaccard}@K_{q_m,\ell}(h_1, h_2) = \frac{|\mathcal{T}_{h_1}(K) \cap \mathcal{T}_{h_2}(K)|}{|\mathcal{T}_{h_1}(K) \cup \mathcal{T}_{h_2}(K)|}.$$
   Evaluate across $K \in \{8, 16, 32, 64\}$ (only over questions where $F_{\text{alive}} \ge 2K$ so random overlap is $\le 50\%$; also report exact random overlap $K / F_{\text{alive}}$ for context). Designate **$K = 16$** (or **$K = 64$** on long streams where $F_{\text{alive}} \ge 128$, matching `paper.tex` Section 5.1) as primary and report the full $K$-sweep table!
2. **Head-vs-Layer-Shared Overlap**: $|\mathcal{T}^{(\ell,h)}_{q_m}(K) \cap \mathcal{T}^{\text{shared}}_{q_m,\ell}(K)| / K$ (directly reusing `observation/plot_head_retrieval.py` semantics).
3. **Sparsity-Driven Horizon Expansion (Fig. 2c Top Right Counts)**:
   Fix per-head historical surviving-token budget $B_{\text{hist}} = (K - R) N$ (identical attention FLOPs to uniform top-$K$ frame retrieval). For each head $h$, greedily skip-pack historical frames in descending order of score using each slot's nucleus size $n_{f,\ell,h} = |\mathcal{I}_{f,\ell,h}^+|$ until budget $B_{\text{hist}}$ is full (`paper.tex` Section 4.4). Record packed frame count $|\mathcal{F}_{\text{sel}}(\ell,h)|$ and expansion factor $|\mathcal{F}_{\text{sel}}(\ell,h)| / (K - R)$ across heads (e.g., comparing sparsest vs. densest head in each layer).

### 5.2 Part 3B — Short-Term Temporal Re-Activation Locality (`TBD_3b` & Fig. 2c Bottom)
For every multi-question video with chronologically ordered questions $q_1, \dots, q_M$ ($M \ge 2$, timestamps $t_{q_1} \le \dots \le t_{q_M}$):
- Let $\mathcal{F}^{(\ell,h)}_m = \mathcal{T}^{(\ell,h)}_{q_m}(K) \subset \mathcal{H}_{t_{q_m}}$ be the top-$K$ historical frames retrieved at query $q_m$ (report both per-KV-head and layer-union $\bigcup_h \mathcal{F}^{(\ell,h)}_m$, at $K \in \{8, 16, 32\}$).
- For every ordered pair $(m, m')$ with $1 \le m < m' \le M$, query step lag $\Delta k = m' - m \ge 1$, and wall-clock lag $\Delta t = t_{q_{m'}} - t_{q_m} \ge 0$:
  - Because $t_{q_m} \le t_{q_{m'}}$, every historical frame in $\mathcal{F}^{(\ell,h)}_m$ remains inside $\mathcal{H}_{t_{q_{m'}}}$ (causal prefix monotonicity, $F_{\text{alive}}(t_{q_{m'}}) \ge F_{\text{alive}}(t_{q_m})$).
  - **Conditional Re-Activation Probability**:
    $$P_{\text{react}}(m, m'; \ell, h) = \frac{|\mathcal{F}^{(\ell,h)}_m \cap \mathcal{F}^{(\ell,h)}_{m'}|}{|\mathcal{F}^{(\ell,h)}_m|}.$$
  - **Exact Hypergeometric Memoryless Null Baseline** (probability a frame from $\mathcal{F}_m$ is re-selected if $q_{m'}$ picks $|\mathcal{F}_{m'}|$ frames uniformly at random from $\mathcal{H}_{t_{q_{m'}}}$):
    $$P_{\text{mem}}(m, m') = \frac{|\mathcal{F}^{(\ell,h)}_{m'}|}{F_{\text{alive}}(t_{q_{m'}})}.$$
  - **Re-Activation Lift Ratio (`TBD_3b`)**:
    $$\mathrm{Lift}(\mathcal{W}) = \frac{\mathbb{E}_{(m,m') \in \mathcal{W}}\big[P_{\text{react}}(m, m')\big]}{\mathbb{E}_{(m,m') \in \mathcal{W}}\big[P_{\text{mem}}(m, m')\big]}.$$
- **Required Stratifications**:
  1. **Local Time-Lag Bins $\Delta t$**: `[0, 30s]`, `(30, 60s]`, `(60, 120s]`, `(120, 300s]`, `>300s` (primary local interval for `TBD_3b`: $\Delta t \le 60\text{s}$ or $\Delta k = 1$ — report all bins so `paper.tex` can state the exact $\Delta t$ threshold cleanly!).
  2. **Query Step-Lag Curve $\Delta k \in \{1, 2, 3, 4, 5, 6, \ge 7\}$**: Mean $P_{\text{react}}(\Delta k)$, 95% video-level bootstrap CI, and corresponding $P_{\text{mem}}(\Delta k)$.
  3. **Same-Activity / Overlapping Event vs. Topic Shift**: Using RVS annotation intervals $[\text{start\_time}_m, \text{end\_time}_m]$, separate pairs with overlapping/adjacent target windows ($\text{start\_time}_{m'} - \text{end\_time}_m \le 30\text{s}$) from disjoint topic-shift pairs ($\text{start\_time}_{m'} - \text{end\_time}_m > 120\text{s}$).
  4. **Exponential Decay Fit**: Fit $P_{\text{react}}(\Delta k) \approx P_\infty + A \cdot \hat{\gamma}^{\Delta k}$ via nonlinear least squares (`scipy.optimize.curve_fit`), reporting $(\hat{P}_\infty, \hat{A}, \hat{\gamma}, R^2)$ to verify smooth exponential decay against DiP-KV's `qa_decay` $\gamma \in (0, 1)$.

### 5.3 Figure 2(c) Real-Data Visualization Specification
- **Top Panel (`obs3_head_retrieval_case.json` + PNG)**: Pick a representative query $q_1$ and layer $\ell^\star$ from a real RVS video with $F_{\text{alive}} \ge 20$ frames where inter-head top-$K$ overlap is near the dataset median and sparsest head packs $\ge 1.5\times$ more historical frames than the densest head under equal token budget. Plot `Shared`, `H0`, `H1`, `H2`, `H3` across frames (extending `observation/plot_head_retrieval.py`) with exact right-margin packed frame counts (`X hist.`).
- **Bottom-Left Panel (`obs3_reactivation_raster.json` + PNG)**: Select a real RVS video with $\ge 4$ chronological questions where $q_1, q_2, q_3$ fall within a local window $\Delta t \le 60\text{s}$ (re-activating an overlapping event cluster) and $q_4$ occurs after a topic shift ($\Delta t > 120\text{s}$, activating new frames). Export exact binary activation matrix `[4, T_frames]` + question texts & timestamps.
- **Bottom-Right Panel (`obs3_decay_curve.json` + PNG)**: Dataset-wide empirical curve of $P_{\text{react}}$ vs. $\Delta k$ (and secondary panel vs. $\Delta t$) with shaded 95% bootstrap CI, exact `Memoryless` dashed baseline, fitted `Decay ∝ γ^Δk` curve, and `No Decay (Lock)` horizontal reference.

---

## 6. Codebase Reuse Map & Engineering Architecture (For Downstream Coding Agent)

### 6.1 Existing Modules to Reuse Directly (Do Not Re-Implement)
| Capability | Existing File & Symbol (Repo-Relative) | Notes |
| :--- | :--- | :--- |
| RVS dataset loading & frame decoding | `icml2027/code/ReKV/observation/data.py` (`RVSDataset`, `decode_frames`, `sample_indices`) | Matches `ReKVStreamVQA` sampling exactly. |
| Causal streaming question cutoffs | `icml2027/code/ReKV/video_qa/flows.py` (`StreamVQA`) & `video_qa/sampling.py` (`stream_prefix_length`) | Guarantees exact streaming causality (`end_time`). |
| Patch-to-RGB spatial boxes ($14{\times}14$) | `icml2027/code/ReKV/observation/spatial.py` (`video_token_layout`) | Exact bilinear alignment boxes for Fig. 2a–b overlays. |
| Model loading & vision feature extraction | `icml2027/code/ReKV/observation/engine.py` (`ObservationEngine`, `INIT_PROMPT`, `question_inputs`) | Loads `LLaVA-OneVision-7B` Qwen2 cleanly in FP16. |
| Exact Stage-1 `frame_info_nucleus` ($\pi, \psi, \mathcal{I}_s^+$) | `icml2027/code/ReKV/model/suprkv/segments.py` (`frame_query_stats`, `frame_info_nucleus_scores`, `compute_info_nucleus_mask`) | Single source of truth for both `headwise=True` and `headwise=False`; also verify parity with `observation/segments.py:mean_frame_info_nucleus`. |
| Pre-RoPE state capture hooks | `icml2027/code/ReKV/observation/segments.py` (`capture_token_states`) | Captures pre-RoPE `q_proj`, `k_proj`, `v_proj` without mutating forward outputs. |
| Retrieval overlap plotting reference | `icml2027/code/ReKV/observation/plot_head_retrieval.py` (`selection_matrix`, `head_overlap_labels`) | Extend for Fig. 2c top panel & per-head token-budget packing counts. |
| KV cache rewind without mutating video prefix | `icml2027/code/ReKV/observation/head_budget.py` (`rewind`) | Essential for clean post-hoc multi-question auditing. |

### 6.2 Proposed New CLI Scripts (Non-Intrusive Additions)
Keep existing web UI (`observation/server.py`) and unit tests untouched; add two clean standalone scripts under `icml2027/code/ReKV/observation/`:

1. **`observation/run_paper_observations.py`** (GPU measurement & aggregation CLI):
   - **Inputs**: `--data-root`, `--model-path`, `--splits ego movie`, `--sample-fps 0.5`, `--dtype float16`, `--max-videos` (default `None` = full split), `--seed 42`, `--topk 8 16 32 64`, `--recent-frames 2`, `--output-dir`.
   - **Memory-Efficient Streaming Design**:
     - Do **not** cache full `[L, T, H_kv, N, d]` FP32 tensors on disk for the entire dataset.
     - During each video's single causal encoding pass, compute on-the-fly per layer/frame:
       - `psi[L, T, H_kv, N]`, `pi[L, T, H_kv, N]`, `vnorm[L, T, H_kv, N]`, `v_dev[L, T, H_kv, N]`, `mask_head[L, T, H_kv, N]`, `mask_shared[L, T, N]`, `summary_key_pre[L, T, H_kv, d]`, and `rms_v[L, H_kv]` + `omega[L, H_kv]`.
     - Accumulate Obs. 2 spatial IoU, nucleus ratio histograms, layer-shared degradation, and Value-scale stats immediately per video.
     - At each question cutoff $t_{q_m}$ (in causal order), run a single question prefill over the uncompressed causal KV prefix (with an SDPA/attention hook recording per-KV-head token attention $a^{(\ell,h)}_{q_m}(f, i)$ on QA-relevant frames and frame-level attention sums $M^{(\ell,h)}_{q_m}(f)$ for all causal frames, plus DiP-KV summary dot-product scores $\bar{z}_{f,\ell,h}$), then rewind the KV cache back to the video prefix.
     - Compute Obs. 1 recall/leakage/output-error and Obs. 3A/3B retrieval overlap, horizon expansion, and re-activation matrices immediately per video; write per-video compact JSON (`per_video/<sample_id>.json`) for resumability and crash tolerance!
     - Only dump full RGB frame + `[H_kv, 14, 14]` arrays for the top-$M$ (e.g., top 5) auto-selected qualitative showcase candidates (`showcase_candidates/`).
2. **`observation/plot_paper_observations.py`** (CPU-only aggregation & plotting CLI):
   - Reads `output-dir/per_video/*.json` and `showcase_candidates/`.
   - Computes global dataset summaries, 95% video-level bootstrap CIs, exponential decay fit, and writes:
     - `summary_metrics.json` (1-to-1 keys for every `[TBD]` in `paper.tex` Section 3)
     - `summary_table.md` (human-readable audit report with mean $\pm$ std, median, IQR, sample sizes)
     - Publication-ready real-data diagnostic figures (PNG + SVG/PDF) for Fig. 2(a), 2(b), 2(c) that `ccf-visual-composer` can directly integrate or verify against `icml2027/figures/observations.pdf`.

---

## 7. Standardized Output Directory & Data Schema

Save all run outputs outside the manuscript source folder (e.g. `results/paper_observations/<run_tag>/` inside `icml2027/code/ReKV/`):

```text
results/paper_observations/<run_tag>/
├── config.json                      # Exact CLI args, model ID, git commit, torch/transformers versions, timestamps
├── summary_metrics.json             # Canonical aggregated numbers mapped 1-to-1 to TBD_1a..TBD_3b & Fig. 2 plots
├── summary_table.md                 # Readable summary + per-split (RVS-Ego / RVS-Movie) breakdown
├── per_video/
│   └── <split>_<index>.json         # Resumable per-video metrics (Obs 1, 2, 3A, 3B)
├── showcase_candidates/
│   ├── obs12_candidate_<rank>.npz   # RGB frame, spatial boxes, QA attn [H_kv,196], vnorm, pi, psi, head masks, shared mask
│   ├── obs3_retrieval_<rank>.json   # Per-head vs shared frame selection matrix + packed counts at query q_1
│   └── obs3_reactivation_<rank>.json# Multi-query (q_1..q_4+) frame activation raster + timestamps + question texts
└── plots/
    ├── fig2a_real_overlays.png      # 4 real RGB 14x14 overlays + measured bar chart
    ├── fig2b_real_overlays.png      # 3 KV heads + Layer-Shared Avg overlay + 4x4 IoU + Nucleus Size bars
    └── fig2c_real_retrieval.png     # Top selection matrix + Bottom-Left multi-query raster + Bottom-Right decay curve
```

### Canonical `summary_metrics.json` Contract
```json
{
  "meta": {
    "model_path": "llava-hf/llava-onevision-qwen2-7b-ov-hf",
    "dtype": "float16",
    "sample_fps": 0.5,
    "layers": 28,
    "q_heads": 28,
    "kv_heads": 4,
    "tokens_per_frame": 196,
    "n_videos": {"ego": 0, "movie": 0, "total": 0},
    "n_frames_total": 0,
    "n_questions_total": 0,
    "n_multi_question_videos": 0
  },
  "paper_tbd_fill": {
    "TBD_1a_qa_evidence_mass_recall_pct": {"mean": null, "std": null, "ci95": [null, null]},
    "TBD_1b_pruned_low_innovation_tokens_pct": {"mean": null, "std": null, "ci95": [null, null]},
    "TBD_2a_inter_head_mask_iou_pct": {"mean": null, "std": null, "ci95": [null, null]},
    "TBD_2b_per_head_retained_ratio_span_pct": {"min_head_mean": null, "max_head_mean": null, "p05": null, "p95": null},
    "TBD_3a_inter_head_topk_overlap_pct": {"K": 16, "mean": null, "std": null, "ci95": [null, null]},
    "TBD_3b_local_reactivation_lift_x": {"delta_t_sec": 60, "lift": null, "ci95": [null, null], "p_react": null, "p_mem": null}
  },
  "obs1_intra_frame": {
    "matched_budget": {
      "vnorm": {"qa_recall": null, "sink_leak_token": null, "sink_leak_mass": null, "sink_leak_rgb": null, "output_rel_err": null},
      "prior": {"qa_recall": null, "sink_leak_token": null, "sink_leak_mass": null, "sink_leak_rgb": null, "output_rel_err": null},
      "self_info": {"qa_recall": null, "sink_leak_token": null, "sink_leak_mass": null, "sink_leak_rgb": null, "output_rel_err": null},
      "random_null": {"qa_recall": null}
    },
    "native_mean_threshold": {"vnorm": {}, "prior": {}, "self_info": {}},
    "sink_value_collapse": {"high_pi_low_qa_median_rel_dev": null, "high_pi_high_qa_median_rel_dev": null}
  },
  "obs2_head_specialization": {
    "iou_matrix_4x4_mean": [],
    "per_layer_mean_iou": [],
    "per_head_mean_keep_ratio_28x4": [],
    "layer_union_coverage": null,
    "single_head_mean_coverage": null,
    "head_exclusive_token_fraction": null,
    "layer_shared_mask_degradation": {
      "sparse_head_peak_drop_loss": null,
      "low_innovation_padding_rate": null,
      "headwise_output_rel_err": null,
      "shared_output_rel_err": null
    },
    "value_scale_max_min_ratio": {"raw_pre_wo": null, "omega_calibrated": null}
  },
  "obs3_temporal_retrieval": {
    "by_K": {
      "8": {"inter_head_overlap": null, "inter_head_jaccard": null, "vs_shared_overlap": null, "horizon_expansion_min_to_max": []},
      "16": {},
      "32": {},
      "64": {}
    },
    "summary_vs_exact_attn_rank_spearman": null,
    "reactivation_by_delta_k": [],
    "reactivation_by_delta_t_bins": [],
    "same_event_vs_topic_shift": {"same_event_lift": null, "topic_shift_lift": null},
    "exp_decay_fit": {"p_inf": null, "amplitude": null, "gamma_hat": null, "r2": null}
  }
}
```

---

## 8. Minimal Verification Checklist & Scientific Integrity Rules

1. **Single Minimal Smoke Check (Keep Strictly Separate from Publication Outputs)**:
   - Run `run_paper_observations.py` on **1 short RVS video** (`max_frames=16`, first 2 questions) into a disposable test directory and assert:
     - All tensor shapes match $(L{=}28, H_q{=}28, H_{\text{kv}}{=}4, N{=}196)$; zero `NaN`/`Inf`.
     - Exact numerical parity (`max_abs_diff < 1e-5`) between `run_paper_observations.py`'s $\psi$ and `model/suprkv/segments.py:frame_info_nucleus_scores`.
     - Strict causality: frame indices visible to $q_m$ never exceed `stream_prefix_length(q_m, end_time * sample_fps)`.
     - Non-degeneracy: $0 < \text{PruneRate} < 1$, $0 < \overline{\mathrm{IoU}} < 1$, and `rewind` preserves exact video KV cache logits across consecutive questions.
   - Delete or isolate smoke outputs so they are never mixed with full-split publication metrics.
2. **Integrity & No-Fabrication Guardrails**:
   - Report all values on the **full frozen 7B model** (`LLaVA-OneVision-7B`); never substitute a `0.5B` debug checkpoint or synthetic data for paper metrics.
   - If any metric exhibits unexpected behavior (e.g., high overlap in early layers $\ell \le 2$ vs. low overlap in mid/deep layers, or `RVS-Ego` vs. `RVS-Movie` differences), preserve and report the full layer-wise and split-wise breakdown honestly in `summary_table.md` so the manuscript claims remain strictly evidence-bound.
   - Do not cherry-pick a showcase frame that contradicts aggregate statistics; record each showcase candidate's exact video ID, timestamp, layer, and percentile rank relative to the dataset distribution.

---

## 9. Handoff Sequence After Execution

1. **Downstream Coding Agent**: Implement `observation/run_paper_observations.py` and `observation/plot_paper_observations.py`, run the single smoke check, then execute the full RVS observation sweep and produce `summary_metrics.json`, `summary_table.md`, and `plots/`.
2. **`ccf-integrity-auditor` / `ccf-paper-writer`**: Reconcile `summary_metrics.json` against Section 3 claims and replace `TBD_1a`–`TBD_3b` in `icml2027/paper.tex` with exact verified statistics.
3. **`ccf-visual-composer`**: Optionally replace or supplement the schematic panels in `icml2027/figures/observations.pdf` with the exported real RGB overlays and empirical curves from `plots/` and `summary_metrics.json`.
