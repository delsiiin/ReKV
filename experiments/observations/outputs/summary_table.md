# DiP-KV Observation Verification Summary Report

## 1. Cohort & Protocol Metadata
- **Model**: `llava-hf/llava-onevision-qwen2-7b-ov-hf` (`float16`, L=28, H_q=28, H_kv=4, N=196)
- **RVS Cohort**: Total **2** videos (`RVS-Ego`: 1, `RVS-Movie`: 1), **2,383** sampled frames (`sample_fps=0.5`), **374** causal questions (2 multi-question videos).
- **Long-Video Context Guardrail**: Max causal prefix = 1800 frames; exact native-RoPE questions = 9, equal-distance frame-aligned RoPE questions = 365.

## 2. Canonical `[TBD]` Fill Table (Section 3 of `paper.tex`)
| Placeholder ID | Value | 95% Video Bootstrap CI | Notes |
| :--- | :--- | :--- | :--- |
| `TBD_1a` (QA Evidence Mass Recall) | **55.62%** (±16.09%) | [55.47%, 55.64%] | Primary GT-interval frames, `self_info` |
| `TBD_1b` (Pruned Low-Innovation Tokens) | **60.17%** (±3.97% across 112 heads) | [60.05%, 60.56%] | All frames, layers, KV heads |
| `TBD_2a` (Inter-Head Spatial Mask IoU) | **49.43%** (±10.98%) | [49.31%, 49.80%] | 6 unordered pairs across 28 layers |
| `TBD_2b` (Per-Head Retained Ratio Span) | **24.0%–44.9%** (P5–P95: 31.0%–43.7%) | Mean intra-layer spread: 6.6% | Across 112 KV heads |
| `TBD_3a` (Inter-Head Top-16 Overlap) | **57.04%** (±30.16%) | [47.48%, 78.59%] | Exact post-hoc QA frame attention |
| `TBD_3b` (Local Re-Activation Lift, Δt ≤ 60s) | **24.91×** (P_react=88.82%, P_mem=3.57%) | [16.46×, 41.94×] | K=16 hypergeometric baseline |

## 3. Observation 1 — Intra-Frame Self-Information vs. Proxies
### Matched-Budget Regime (Primary, GT Evidence Frames)
| Proxy | Keep Ratio | QA Evidence Recall | Enrichment | Sink Leakage (Token) | Sink Leakage (Mass) | Sink Leakage (RGB) | Output Rel. Err |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Value Norm ||v_i|| | 39.90% | **36.58%** | 0.93× | 10.99% | 10.94% | 28.16% | 0.684 |
| Self-Attn Prior π_i | 39.90% | **56.48%** | 1.44× | 34.42% | 32.85% | 20.83% | 0.401 |
| Self-Info ψ_i (Ours) | 39.90% | **55.62%** | 1.42× | 25.23% | 26.12% | 20.95% | 0.411 |
| Random Null (Analytical) | 39.90% | 39.90% | 1.00× | — | — | — | — |

### Native Mean Threshold Regime (GT Evidence Frames)
| Proxy | Keep Ratio | QA Evidence Recall | Enrichment | Sink Leakage (Token) | Output Rel. Err |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Value Norm ||v_i|| | 48.15% | 43.51% | 0.91× | 14.90% | 0.586 |
| Self-Attn Prior π_i | 41.30% | 57.87% | 1.42× | 35.02% | 0.387 |
| Self-Info ψ_i (Ours) | 39.90% | 55.62% | 1.42× | 25.23% | 0.411 |

- **Sink Value Collapse Diagnostic (Top-10% π tokens)**: Low-QA sink candidates mean relative Value deviation = `0.993` vs. High-QA target candidates = `1.018`.
- **Top-8 Audit Frames Secondary Check (`self_info` matched-budget)**: QA Recall = `73.93%` vs. `vnorm` `30.76%`, Sink Leakage = `27.01%` vs. `prior` `37.29%`.

## 4. Observation 2 — Inter-Head Spatial Specialization & Layer-Shared Degradation
- **Layer-Union Coverage vs. Single-Head Coverage**: `66.13%` vs. `39.83%` (Head-exclusive tokens = `19.93%` of frame / `30.00%` of union).
- **Layer-Shared Avg. Mask Degradation**: Sparse-head peak drop loss = `13.41%`, Low-innovation padding rate = `22.44%` (mean normalized ψ/ψ̄ on padded tokens = `0.838`).
- **Matched-Token Output Reconstruction Error (Prop. 4.1)**: Head-wise = `0.3109` vs. Layer-Shared = `0.3172`.
- **Pre-`o_proj` Value Scale Max/Min Ratio**: Raw = `1.57×` -> `ω`-calibrated = `1.62×`.

## 5. Observation 3A — Temporal Head Specialization & Horizon Expansion
| Top-K | Valid Qs | Exact Inter-Head Overlap | Exact Jaccard | vs. Shared | Summary Overlap | Random Base | Packed Frames (Min–Max Head) | Horizon Exp. (Min–Max) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 374 | **54.41%** | 44.34% | 69.09% | 46.74% | 1.66% | 14.4–16.8 | 2.39×–2.80× |
| 16 | 374 | **57.04%** | 46.22% | 71.19% | 50.31% | 3.32% | 33.7–38.7 | 2.41×–2.77× |
| 32 | 374 | **55.63%** | 43.20% | 70.68% | 53.40% | 6.65% | 72.0–81.7 | 2.40×–2.72× |
| 64 | 374 | **55.89%** | 41.69% | 71.36% | 58.04% | 13.30% | 148.3–167.0 | 2.39×–2.69× |
- **DiP-KV Summary Key vs. Exact Post-Hoc Frame Attention Spearman ρ**: `0.702` (±0.206).

## 6. Observation 3B — Temporal Re-Activation Locality (Primary K=16)
| Time-Lag Bin Δt | Pairs | P_react | P_mem | Lift | 95% CI |
| :--- | ---: | ---: | ---: | ---: | :--- |
| 0-30s | 4,379 | 88.62% | 3.33% | **26.57×** | [17.45×, 39.51×] |
| 30-60s | 956 | 89.75% | 4.62% | **19.43×** | [14.42×, 95.71×] |
| 60-120s | 832 | 90.36% | 5.30% | **17.06×** | [17.06×, 17.06×] |
| 120-300s | 6,170 | 75.93% | 2.76% | **27.51×** | [18.45×, 35.52×] |
| >300s | 27,629 | 50.75% | 1.41% | **36.09×** | [19.46×, 39.12×] |

- **Same-Event (gap ≤ 30s) vs. Topic Shift (gap > 120s)**: Lift = `28.06×` (P_react=78.62%) vs. `36.13×` (P_react=49.18%).
- **Exponential Decay Fit (`P_inf + A * gamma^Δk`)**: `P_inf=0.7101`, `A=0.1826`, `gamma_hat=0.9563`, `R^2=0.9985`.

## 7. Per-Split Breakdown (`RVS-Ego` vs. `RVS-Movie`)
| Split | Videos | Frames | Qs | TBD_1a Recall | TBD_1b Prune | TBD_2a IoU | TBD_3a Ov@16 | TBD_3b Lift (≤60s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ego` | 1 | 1,800 | 259 | 55.64% | 60.05% | 49.31% | 47.48% | 41.94× |
| `movie` | 1 | 583 | 115 | 55.47% | 60.56% | 49.80% | 78.59% | 16.46× |

## 8. Promoted Real-Data Showcase Assets
- `obs12`: ['experiments/observations/outputs/showcase_candidates/obs12_candidate_1.npz', 'experiments/observations/outputs/showcase_candidates/obs12_candidate_2.npz']
- `obs3_retrieval`: ['experiments/observations/outputs/showcase_candidates/obs3_retrieval_1.json', 'experiments/observations/outputs/showcase_candidates/obs3_retrieval_2.json']
- `obs3_reactivation`: ['experiments/observations/outputs/showcase_candidates/obs3_reactivation_1.json']
