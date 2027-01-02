# DiP-KV Observation Verification Summary Report

## 1. Cohort & Protocol Metadata
- **Model**: `llava-hf/llava-onevision-qwen2-7b-ov-hf` (`float16`, L=28, H_q=28, H_kv=4, N=196)
- **RVS Cohort**: Total **6** videos (`RVS-Ego`: 5, `RVS-Movie`: 1), **9,597** sampled frames (`sample_fps=0.5`), **961** causal questions (6 multi-question videos).
- **Long-Video Context Guardrail**: Max causal prefix = 1800 frames; exact native-RoPE questions = 33, equal-distance frame-aligned RoPE questions = 928.

## 2. Canonical `[TBD]` Fill Table (Section 3 of `paper.tex`)
| Placeholder ID | Value | 95% Video Bootstrap CI | Notes |
| :--- | :--- | :--- | :--- |
| `TBD_1a` (QA Evidence Mass Recall) | **57.07%** (±15.78%) | [55.99%, 58.84%] | Primary GT-interval frames, `self_info` |
| `TBD_1b` (Pruned Low-Innovation Tokens) | **60.42%** (±3.79% across 112 heads) | [60.04%, 60.77%] | All frames, layers, KV heads |
| `TBD_2a` (Inter-Head Spatial Mask IoU) | **49.20%** (±11.07%) | [48.56%, 49.84%] | 6 unordered pairs across 28 layers |
| `TBD_2b` (Per-Head Retained Ratio Span) | **25.0%–45.2%** (P5–P95: 31.5%–43.3%) | Mean intra-layer spread: 6.5% | Across 112 KV heads |
| `TBD_3a` (Inter-Head Top-16 Overlap) | **53.31%** (±30.45%) | [47.85%, 63.10%] | Exact post-hoc QA frame attention |
| `TBD_3b` (Local Re-Activation Lift, Δt ≤ 60s) | **33.29×** (P_react=88.40%, P_mem=2.66%) | [21.32×, 52.71×] | K=16 hypergeometric baseline |

## 3. Observation 1 — Intra-Frame Self-Information vs. Proxies
### Matched-Budget Regime (Primary, GT Evidence Frames)
| Proxy | Keep Ratio | QA Evidence Recall | Enrichment | Sink Leakage (Token) | Sink Leakage (Mass) | Sink Leakage (RGB) | Output Rel. Err |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Value Norm ||v_i|| | 39.67% | **37.12%** | 0.95× | 10.18% | 9.93% | 28.96% | 0.688 |
| Self-Attn Prior π_i | 39.67% | **57.98%** | 1.49× | 33.20% | 31.37% | 21.93% | 0.391 |
| Self-Info ψ_i (Ours) | 39.67% | **57.07%** | 1.47× | 24.11% | 24.73% | 22.10% | 0.398 |
| Random Null (Analytical) | 39.67% | 39.67% | 1.00× | — | — | — | — |

### Native Mean Threshold Regime (GT Evidence Frames)
| Proxy | Keep Ratio | QA Evidence Recall | Enrichment | Sink Leakage (Token) | Output Rel. Err |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Value Norm ||v_i|| | 48.16% | 44.26% | 0.93× | 14.23% | 0.590 |
| Self-Attn Prior π_i | 40.98% | 59.27% | 1.47× | 33.78% | 0.378 |
| Self-Info ψ_i (Ours) | 39.67% | 57.07% | 1.47× | 24.11% | 0.398 |

- **Sink Value Collapse Diagnostic (Top-10% π tokens)**: Low-QA sink candidates mean relative Value deviation = `0.999` vs. High-QA target candidates = `1.015`.
- **Top-8 Audit Frames Secondary Check (`self_info` matched-budget)**: QA Recall = `74.26%` vs. `vnorm` `29.33%`, Sink Leakage = `26.98%` vs. `prior` `37.22%`.

## 4. Observation 2 — Inter-Head Spatial Specialization & Layer-Shared Degradation
- **Layer-Union Coverage vs. Single-Head Coverage**: `65.97%` vs. `39.58%` (Head-exclusive tokens = `20.04%` of frame / `30.20%` of union).
- **Layer-Shared Avg. Mask Degradation**: Sparse-head peak drop loss = `13.68%`, Low-innovation padding rate = `22.53%` (mean normalized ψ/ψ̄ on padded tokens = `0.838`).
- **Matched-Token Output Reconstruction Error (Prop. 4.1)**: Head-wise = `0.3150` vs. Layer-Shared = `0.3193`.
- **Pre-`o_proj` Value Scale Max/Min Ratio**: Raw = `1.55×` -> `ω`-calibrated = `1.60×`.

## 5. Observation 3A — Temporal Head Specialization & Horizon Expansion
| Top-K | Valid Qs | Exact Inter-Head Overlap | Exact Jaccard | vs. Shared | Summary Overlap | Random Base | Packed Frames (Min–Max Head) | Horizon Exp. (Min–Max) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 961 | **50.74%** | 40.47% | 66.60% | 46.04% | 1.31% | 14.4–17.0 | 2.40×–2.84× |
| 16 | 961 | **53.31%** | 42.63% | 68.65% | 48.92% | 2.62% | 33.9–39.3 | 2.42×–2.81× |
| 32 | 961 | **54.33%** | 42.87% | 69.66% | 52.37% | 5.23% | 72.5–82.8 | 2.42×–2.76× |
| 64 | 961 | **55.61%** | 42.56% | 70.98% | 56.17% | 10.46% | 149.3–168.5 | 2.41×–2.72× |
- **DiP-KV Summary Key vs. Exact Post-Hoc Frame Attention Spearman ρ**: `0.657` (±0.207).

## 6. Observation 3B — Temporal Re-Activation Locality (Primary K=16)
| Time-Lag Bin Δt | Pairs | P_react | P_mem | Lift | 95% CI |
| :--- | ---: | ---: | ---: | ---: | :--- |
| 0-30s | 8,785 | 88.33% | 2.58% | **34.18×** | [23.09×, 48.79×] |
| 30-60s | 1,663 | 88.78% | 3.03% | **29.27×** | [16.16×, 98.99×] |
| 60-120s | 832 | 90.36% | 5.30% | **17.06×** | [17.06×, 17.06×] |
| 120-300s | 13,229 | 76.73% | 2.13% | **35.99×** | [25.52×, 51.89×] |
| >300s | 67,401 | 48.73% | 1.28% | **38.11×** | [32.67×, 40.39×] |

- **Same-Event (gap ≤ 30s) vs. Topic Shift (gap > 120s)**: Lift = `37.12×` (P_react=77.98%) vs. `37.23×` (P_react=46.37%).
- **Exponential Decay Fit (`P_inf + A * gamma^Δk`)**: `P_inf=0.6996`, `A=0.1947`, `gamma_hat=0.9344`, `R^2=0.9988`.

## 7. Per-Split Breakdown (`RVS-Ego` vs. `RVS-Movie`)
| Split | Videos | Frames | Qs | TBD_1a Recall | TBD_1b Prune | TBD_2a IoU | TBD_3a Ov@16 | TBD_3b Lift (≤60s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ego` | 5 | 9,014 | 846 | 57.12% | 60.41% | 49.17% | 49.87% | 47.51× |
| `movie` | 1 | 583 | 115 | 55.47% | 60.56% | 49.80% | 78.59% | 16.46× |

## 8. Promoted Real-Data Showcase Assets
- `obs12`: ['experiments/observations/outputs/showcase_candidates/obs12_candidate_1.npz', 'experiments/observations/outputs/showcase_candidates/obs12_candidate_2.npz', 'experiments/observations/outputs/showcase_candidates/obs12_candidate_3.npz']
- `obs3_retrieval`: ['experiments/observations/outputs/showcase_candidates/obs3_retrieval_1.json', 'experiments/observations/outputs/showcase_candidates/obs3_retrieval_2.json', 'experiments/observations/outputs/showcase_candidates/obs3_retrieval_3.json']
- `obs3_reactivation`: ['experiments/observations/outputs/showcase_candidates/obs3_reactivation_1.json', 'experiments/observations/outputs/showcase_candidates/obs3_reactivation_2.json', 'experiments/observations/outputs/showcase_candidates/obs3_reactivation_3.json']
