# ReKV

Official PyTorch code of "Streaming Video Question-Answering with In-context Video KV-Cache Retrieval", *ICLR* 2025.

## Abstract

We propose **ReKV**, a novel, training-free approach that integrates seamlessly with existing Video Large Language Models (Video-LLMs) to enable efficient streaming video question-answering (**StreamingVQA**).

Traditional VideoQA systems struggle with long videos, as they must process the entire video before responding to queries, and repeat this process for each new question. In contrast, our approach analyzes long videos in a streaming fashion, allowing for prompt responses as soon as user queries are received. 
- Building on a common Video-LLM, we first incorporate a sliding-window attention mechanism, ensuring that input frames attend to a limited number of preceding frames, thereby reducing computational overhead.
- To prevent information loss, we store processed video key-value caches (KV-Caches) in RAM and disk, reloading them into GPU memory as needed. 
- Additionally, we introduce a retrieval method that leverages an external retriever or the parameters within Video-LLMs to retrieve only query-relevant KV-Caches, ensuring both efficiency and accuracy in question answering.

ReKV enables the separation of video analyzing and question-answering across different processes and GPUs, significantly enhancing the efficiency of StreamingVQA. 
Through comprehensive experimentation, we validate the efficacy and practicality of our approach, which significantly boosts efficiency and enhances applicability over existing VideoQA models.

## Directory Structure

```
.
├── data        processed benchmarks
├── model
│   ├── rekv    ReKV model adapters, attention, and retrieval cache
│   ├── suprkv  SuPr-KV runtime, compression, and retrieval
│   ├── streamkv semantic segments, guided compression, adaptive retrieval
│   ├── livevlm  clip filtering, VSB cache compression and PaR retrieval
│   ├── mukv     multi-grained KV cache, dual-signal compression and context reranking
│   ├── hermes   hierarchical short/mid/long-term KV memory, folding and RoPE re-indexing
│   ├── streamingtom causal temporal reduction and online quantized memory
│   ├── infinipot Qwen block prefill and TaR + Value Norm KV compression
│   └── native original model inference
├── model_zoo   optional local Video-LLM checkpoints
├── results     evaluation results
└── video_qa    code for StreamingVQA & OfflineVQA
```

ReKV modules are imported from `model.rekv` (for example,
`model.rekv.llava_onevision_rekv` and `model.rekv.patch`); SuPr-KV modules
are imported from `model.suprkv`. SuPr-KV reuses the decoder patch,
attention primitives, and QA adapter from `model.rekv`.

`video_qa/model_paths.py` contains the single model registry, `MODEL_PATHS`.
Every listed model supports `native`, `rekv`, and `suprkv` on
both offline and streaming routes. Architecture resolution is shared across
methods; there are no separate method-specific model lists.

`streamkv` supports the shared evaluation datasets, including StreamingBench,
using the LLaVA-OneVision presets. Its segmentation, budget
allocation, attention, generation and CUDA cache manager follow the supplied
`StreamKV/` source. Streaming questions sharing the same sampled prefix reuse
the video archive and retrieve independently; a changed prefix is re-encoded.
This retains one archive without cloning a second full video KV snapshot.
See [StreamKV source adaptation](model/streamkv/README.md) for the Python CLI
defaults, the separate reference experiment profile, and differential tests.

```bash
bash run_methods.sh streamkv -- --dataset streamingbench_omni --num_chunks 1 --max_samples 5
python -m video_qa.run_eval --method streamkv --model llava_ov_7b --dataset mlvu --max_samples 5
```

### LiveVLM

Use `--method livevlm --model llava_ov_7b` with the repository's Hugging Face
OneVision weights. The port follows the supplied LiveVLM checkout at
`8b84be8` and runs in the ReKV environment.

1. The MLVU profile samples at 0.5 FPS with an integer stride computed from
   the rounded source FPS. Videos longer than 30 minutes use 0.2 FPS. In each
   32-frame clip, SigLIP features are projected and pooled to 196 tokens per
   frame. The first frame is retained, along with each frame whose mean
   patch cosine similarity to its immediate predecessor is below 0.8.
2. The system/user prefix enters the first clip prefill. Each decoder layer
   appends raw keys and values, applies RoPE at contiguous cache positions,
   and computes causal attention. Once the cache reaches `--cache_size`
   (12,000 tokens), VSB scores history with the last 32 pre-RoPE queries.
   Each KV head keeps ranked and scattered tokens in chronological order.
   The prefix and the last `--recent_frames` (2 × 196 tokens) are protected.
3. On question prefill, PaR averages the leading query states over the
   tokenized length of `Question: <question>`. Per KV head it ranks complete
   `--chunk_size` groups using their mean keys and retrieves
   `floor(num_chunks * retr_ratio)` in chronological order. The prefix,
   recent tokens and incomplete final chunk accompany them. Greedy decoding
   uses this temporary cache. The next question or clip reuses the video KV.

The reference defaults are `--scatter_ratio 0.5 --chunk_size 16 --retr_ratio 0.4`.
MC questions use the upstream option formatting and an 8-token generation limit.
`--max_new_tokens` sets a different limit. Streaming questions flush the pending
partial clip at their visible prefix. ODVBench and proactive polling use their
benchmark-specific windows and prompts. Results are written under
`results/livevlm/<model>/<dataset>/`.

```bash
python -m video_qa.run_eval --method livevlm --dataset mlvu --gpus 0 --max_samples 1
bash run_methods.sh livevlm -- --dataset egoschema --gpus 0 --max_samples 1
python -m unittest tests.test_livevlm
```

The tensor differential test uses `LiveVLM/modules/cache_utils.py` when that
checkout is present. It compares both keys and values with the original
compression and retrieval functions for grouped-query attention, protected
recent frames, incomplete chunks and the scatter and retrieval ratio endpoints.
A GPU comparison used the same FP16 weights and EgoSchema video in both
runtimes. The reference profile processed 90 frames in three clips, producing
cache lengths of 4,718, 9,814 and 12,000. A second run used 18 frames in five
clips with a 512-token budget to trigger eviction repeatedly. All 28 layers
had bitwise-identical video keys and values after every clip in both runs.
Two questions asked after the first and last clips produced identical greedy
token IDs in all eight answers.

### StreamingTOM

Use `--method streamingtom --model llava_ov_7b` with the repository's Hugging Face
OneVision checkpoint. The implementation follows the supplied StreamingTOM source
at commit `6c66b05` and runs in the existing ReKV environment.

1. The last retained SigLIP layer computes incoming attention averaged over heads
   and queries. Bilinear pooling maps projected patch features and attention
   scores to the same 196 positions per frame.
2. CTR compares each patch with the same position in the preceding frame,
   including across encoder batches. Static patches undergo density-peaks
   clustering and merging. Dynamic patches are selected by attention. The
   retained tokens return to spatial order before language-model prefill.
3. OQM keeps the 14-token system/user prefix unquantized. Each decoder layer
   stores one mean pre-RoPE key per frame for retrieval, and quantizes the
   post-RoPE visual KV per channel across that frame's tokens. Encoding uses
   the prefix and the most recent window. Disabling quantization reproduces
   the source ablation, which uses the entire retained history during encoding.
4. A question-only pass selects frame groups independently in every layer by
   cosine similarity. The budget rounds up to whole groups and selected groups
   return to chronological order. The retrieval pass applies RoPE to the
   concatenated historical and question keys as in the source. Generation
   starts a fresh cache from the selected stored KV and appends the question
   and assistant-turn suffix. Later questions reuse the video memory.

The reference defaults retain 50 tokens per frame, encode 32 frames per batch,
use 4-bit KV, keep a 4,800-token encode window and retrieve up to
`ceil(12544 / 50)` frame groups per layer. Method options use the lowercase
names of the source settings. Keep `--ctr_retain_tokens` and `--oqm_group_size`
equal. For 2-bit packing choose a group size divisible by four and a window
that is a multiple of that size.

`--cache_size` (also `--cache-size`) optionally limits persistent OQM storage in
the same FP16-equivalent tokens as SuPr-KV's `--budget_tokens`. The byte budget
is `cache_size × 4 × sum(kv_heads × head_dim over decoder layers)`. It covers
the 14-token prefix, visual KV, quantization scales and minima, frame retrieval
keys and their Python metadata. Shared tensor storage is counted once. When a
batch reaches the budget, OQM permanently evicts the oldest complete frames
across all layers until the cache fits strictly below it. Later encoding and
questions use the surviving frames. Omitting the option retains the full OQM
history. Model weights and temporary encoding, retrieval and generation tensors
use additional GPU memory. A budget too small for the prefix and one frame
raises an error with the minimum `cache_size` for the active configuration.

Offline evaluation defaults to the source's `--sample_fps auto`. It samples
uniformly at 0.5 FPS for videos up to 30 minutes and at 0.2 FPS for longer
videos. A numeric FPS overrides the rate. Streaming benchmarks use the
repository's prefix or polling rules at 0.5 FPS by default, and ODVBench
uses its 1 FPS question-window sampler. At each question boundary, pending
frames are encoded even when they form a partial batch. A cutoff with zero
sampled frames uses the system/user prefix for text-only generation.

```bash
bash run_methods.sh streamingtom -- --dataset egoschema --gpus 0 --max_samples 1
python -m video_qa.run_eval --method streamingtom --dataset streamingbench_real \
    --gpus 0 --max_samples 1 --cache_size 8192 --oqm_retrieval_max_tokens 500
python -m unittest tests.test_streamingtom
```

The tests compare CTR and both OQM storage modes against the local upstream
checkout when present. A GPU comparison used the same FP16 checkpoint and six
EgoSchema frames, with two frames per batch, a 100-token encode window and an
80-token retrieval budget. Both runtimes selected the same two frames in all
28 decoder layers and generated the same token IDs. The relative L2 difference
in the reconstructed window keys was 0.0054 across the two Transformers
environments. Evaluation predictions are saved under
`results/streamingtom/<model>/<dataset>/`.

### InfiniPot

`infinipot` adapts the supplied InfiniPot-V implementation to the shared dataset
routes using Qwen2.5-VL and LLaVA-OneVision presets. The Python CLI defaults use
32 temporal units per block and retain 24: Qwen units are temporal grids,
whereas OneVision units are sampled frames (normally 196 tokens each). Both
sample up to 768 raw frames at 2 FPS and generate up to 300 tokens. RVS questions
use only their visible video prefix. Both models reuse video prefill across
questions sharing that prefix, in block and native video generation paths, and
clone KV for each answer. One extra video KV snapshot remains on the model
device; a new prefix rebuilds it. Native decoding retains its generation settings.
The shell script supplies its own budget
settings; append explicit overrides when comparing models.
See [algorithm flow, source parameters, and validation](model/infinipot/README.md).

```bash
bash run_infinipot.sh --dataset mlvu --max_samples 5
bash run_infinipot.sh --dataset rvs_movie --max_samples 1
# OneVision: 41 * 196 = 8036 visual KV tokens, within an 8192-token budget.
bash run_infinipot.sh --model llava_ov_7b --block_size 41 --compress_frame_num 31
```

### MuKV

Use `--method mukv` with the repository's LLaVA-OneVision presets (`llava_ov_0.5b`,
`llava_ov_7b`, `llava_ov_72b`). The port follows the supplied `MuKV/` source
implementation (multi-grained KV cache + dual-signal token compression +
two-stage context-aware reranking) adapted to the Transformers 5 runtime.

1. Visual tokens (196 per frame) are partitioned into patch (`49`), frame (`196`)
   and segment (`784`) blocks and prefilled independently from the system/user
   initial prompt KV cache.
2. Dual-signal token compression scores each block's visual tokens by combining
   normalized incoming attention importance with temporal variation / high-frequency
   FFT energy (`--fft_method fft|diff|spectral_entropy`), retaining granularity-specific
   token ratios (`0.1`, `0.1`, `0.8` in the main experiment profile) in chronological
   order and storing compressed KV blocks plus last-layer mean key representatives on CPU.
3. On question answering, stage-1 cosine retrieval over-fetches `2 × topk` blocks per
   granularity (`20`, `32`, `12` target blocks for `--retrieve_size 64`), extracts a
   global scene context vector from the top-`N` coarse blocks, and reranks medium- and
   fine-grained blocks by combining query relevance and scene consistency before
   concatenating retrieved KV blocks with the initial prompt KV for greedy decoding.

Streaming evaluation incrementally encodes visible video prefixes in 64-frame chunks
and flushes partial chunks at question cutoffs, reusing the multi-grained CPU archive
across later questions. Results are saved under `results/mukv/<model>/<dataset>/`.

```bash
bash run_methods.sh mukv -- --dataset rvs_ego --gpus 0 --max_samples 1
python -m video_qa.run_eval --method mukv --model llava_ov_0.5b --dataset rvs_ego --gpus 0 --max_samples 1
python -m unittest tests.test_mukv
```

### HERMES

Use `--method hermes` with LLaVA-OneVision (`llava_ov_0.5b`, `llava_ov_7b`,
`llava_ov_72b`) or Qwen2.5-VL (`qwen2_5_vl_3b`, `qwen2_5_vl_7b`, `qwen2_5_vl_72b`)
presets. The port follows the supplied `HERMES/` source implementation
(hierarchical short/mid/long-term KV cache memory, top-down cross-layer score
refinement, long-term summary folding, and 1D RoPE / 3D M-RoPE key re-rotation)
adapted to the Transformers 5 runtime.

1. Video frames are encoded incrementally in `--encode_chunk_size` (16) frame
   batches on top of the system/user prompt KV cache. After each chunk (and at
   each streaming question cutoff), semantic anchor queries (`local`, `global`,
   and `mixed`) conditioned on the latest conversation history probe layer-wise
   attention importance once the cache exceeds `--kv_size` (6,000 tokens).
2. Decoder layers are partitioned by depth (`--short_term_ratio 0.1`,
   `--long_term_ratio 0.3`) into short-term (exponential recency focus),
   mid-term (interpolated recency and mixed-query attention), and long-term
   (global-query attention) memory tiers, refined top-down across layers with
   tier weights (`--gamma_long 0.4`, `--gamma_mid 0.3`, `--gamma_short 0.1`).
3. Long-term layers fold pruned visual tokens into a single summary KV token
   after aligning pruned keys to the summary position via 1D RoPE (OneVision)
   or 3D M-RoPE (Qwen2.5-VL) delta rotation. Offline benchmarks compact kept
   positions left after pruning (`--streaming false`), whereas streaming routes
   preserve logical positions until approaching `max_position_embeddings - 1024`
   (`--streaming true`, selected automatically via `--streaming auto`). Question
   and answer tokens are truncated from the KV cache after each turn while
   conversation history drives subsequent anchor prediction. Results are saved
   under `results/hermes/<model>/<dataset>/`.

```bash
bash run_methods.sh hermes -- --dataset rvs_ego --gpus 0 --max_samples 1
python -m video_qa.run_eval --method hermes --model llava_ov_7b --dataset egoschema --gpus 0 --max_samples 1
python -m video_qa.run_eval --method hermes --model qwen2_5_vl_7b --dataset rvs_ego --gpus 0 --max_samples 1
python -m unittest tests.test_hermes
```

## Preparation

Our setup: Ubuntu 22.04, CUDA 12.6, 8x Nvidia H800 (80GB)

- Clone this repo: `git clone https://github.com/Becomebright/ReKV.git`
- Prepare the conda environment: `bash prepare.sh`
- Pretrained Video-LLMs are loaded by Hugging Face model ID and downloaded automatically on first use (then reused from the Hugging Face cache). No manual download to `model_zoo/` is required. Set `HF_HOME` to customize the cache location. Supported models:
  - [llava-onevision-qwen2-0.5b-ov-hf](https://huggingface.co/llava-hf/llava-onevision-qwen2-0.5b-ov-hf)
  - [llava-onevision-qwen2-7b-ov-hf](https://huggingface.co/llava-hf/llava-onevision-qwen2-7b-ov-hf)
  - [llava-onevision-qwen2-72b-ov-hf](https://huggingface.co/llava-hf/llava-onevision-qwen2-72b-ov-hf)
  - [Video-LLaVA-7B-hf](https://huggingface.co/LanguageBind/Video-LLaVA-7B-hf)
  - Qwen2.5-VL Instruct: `qwen2_5_vl_3b`, `qwen2_5_vl_7b`, `qwen2_5_vl_72b` (all methods: native, ReKV and SuPr-KV)
- Download benchmarks under `data/`
  - [MLVU-dev-mc](https://huggingface.co/datasets/MLVU/MVLU)
  - [QAEgo4D-test-mc](https://huggingface.co/datasets/Becomebright/QAEgo4D-MC-test/tree/main)
  - [EgoSchema-full](https://huggingface.co/datasets/lmms-lab/egoschema)
  - [ActivityNet-QA](https://huggingface.co/datasets/lmms-lab/ActivityNetQA)
  - [RVS](https://huggingface.co/datasets/Becomebright/RVS)
  - [CGBench](https://huggingface.co/datasets/CG-Bench/CG-Bench)
  - [StreamingBench videos](https://huggingface.co/datasets/mjuicem/StreamingBench)
  - The `data/` folder should be arranged as:
    ```
    data
    ├── activitynet_qa
    │   ├── test.json
    │   └── videos
    ├── cgbench
    │   ├── full_mc.json
    │   └── videos
    ├── egoschema
    │   ├── full.json
    │   └── videos
    ├── mlvu
    │   ├── dev_debug_mc.json
    │   └── videos
    ├── qaego4d
    │   ├── test_mc.json
    │   └── videos
    └── rvs
        ├── ego
        │   ├── ego4d_oe.json
        │   └── videos
        └── movie
            ├── movienet_oe.json
            └── videos
    ```
- Increases the memory map limit for processes (needed for offloading KV-Caches): `sudo sysctl -w vm.max_map_count=262144`

## Evaluation

### ODVBench

Use `--dataset odvbench` with `rekv`, `suprkv`, `streamkv`, `streamingtom`, `livevlm`, `mukv`, `hermes`, `infinipot`, or
`native`. Place `ODVbench.json`, `TS_Retrieval.zip`, `TOI_Recognition.zip`, and
`TR_Analysis.zip` in `data/odvbench/`. Workers read extracted MP4s from their
annotated paths when available, or stage the current video from its ZIP.
The release contains 6,348 questions across 1,190 videos. `--max_samples`
counts videos and includes every question for each selected video.

Each question starts with its own annotated time window. The default 1 FPS
setting reproduces StreamForest's `dynamic_fps1` midpoint sampling, including
its four-frame minimum when enough frames are available and its 2,048-frame
cap. The prompt includes the sampled time range, lettered choices and the
reference answer instruction. Generation uses up to 16 tokens. InfiniPot
also honors its configured frame budget. Use `--sample_fps 1` with
`run_methods.sh` to override the script's per-method sampling rates.

```bash
# All four cache methods on one GPU, using their configured cache settings
bash run_methods.sh -- --dataset odvbench --sample_fps 1 --gpus 1 --resume

# Native baseline on one video, followed by scoring the saved predictions
python -m video_qa.run_eval --dataset odvbench --method native --max_samples 1 --gpus 1
python -m video_qa.run_eval --dataset odvbench --method native --max_samples 1 --only_eval
```

`results.csv` contains the source question index, window, task labels, ground
truth, raw response and extracted choice. `odvbench_metrics.json` reports
accuracy in percent for each task, subtask and available subsubtask. Within a
task, empty responses are excluded from the denominator and unparseable nonempty
responses count as incorrect. The overall `odvbench_accuracy` weights the three
task accuracies by their question counts, following StreamForest's group scorer.

### OVO-Bench

Use `--dataset ovobench` with `rekv`, `suprkv`, `streamkv`, `streamingtom`,
`livevlm`, `mukv`, `hermes`, `infinipot`, or `native`. Place `ovo_bench_new.json` and the
unpacked `src_videos/` directory under `data/ovobench/` (for example, concat
and untar `src_videos.tar.parta*` in `data/ovobench/`). If `src_videos/` is
absent and pre-chunked clips are unpacked under `data/ovobench/chunked_videos/`,
workers automatically fall back to evaluating each query's chunked clip.

| Category | Tasks | Queries | Evaluation |
| --- | --- | ---: | --- |
| Backward Tracing | `EPM`, `ASI`, `HLD` | 631 | Multiple-choice accuracy (macro average over tasks) |
| Real-Time Visual Perception | `OCR`, `ACR`, `ATR`, `STU`, `FPD`, `OJR` | 837 | Multiple-choice accuracy (macro average over tasks) |
| Forward Active Responding | `REC`, `SSR`, `CRR` | 1,567 | Count / Yes-No accuracy (macro average over tasks) |

The release contains 3,035 queries (from 1,640 annotation entries) across 644
videos. `--max_samples` counts videos and includes every query belonging to each
selected video. Queries on the same source video are ordered chronologically by
`realtime` and evaluated incrementally over `[0, ceil(realtime)]` using the
reference OVO-Bench prompt templates (`BR`, `REC`, `SSR`, `CRR`) and a 16-token
generation limit.

```bash
# All cache methods on one GPU
bash run_methods.sh -- --dataset ovobench --gpus 0 --resume

# Single method on one video, then rescore the saved predictions
python -m video_qa.run_eval --dataset ovobench --method rekv --max_samples 1 --gpus 0
python -m video_qa.run_eval --dataset ovobench --method rekv --max_samples 1 --only_eval
```

`results.csv` stores the video ID, source annotation ID, forward `test_idx`,
category, task, timestamps, prompt question, ground truth, and raw response.
`ovobench_metrics.json` reports per-task accuracy, macro-averaged category
accuracies (`backward`, `realtime`, `forward`), and their average
`ovobench_accuracy`, matching `OVO-Bench/utils/OVOBenchScore.py`.

### StreamingBench

The four annotation files under `data/streamingbench/` contain the StreamKV
reference questions, grouped by video and ordered by time. Place the original
dataset ZIPs beside these annotations in `data/streamingbench/`. Each worker extracts its current video
to a temporary directory and releases it after use. If the MP4 already exists
at the annotation's `video_path`, the worker reads it directly.

| Dataset | Videos | Questions | Evaluation |
| --- | ---: | ---: | --- |
| `streamingbench_omni` | 300 | 1,500 | Multiple-choice accuracy |
| `streamingbench_real` | 498 | 2,495 | Multiple-choice accuracy |
| `streamingbench_sqa` | 50 | 250 | Multiple-choice accuracy |
| `streamingbench_proactive` | 50 | 250 | Trigger-time and answer accuracy |

Each method uses its supported model presets. The inputs are visual frames
and question text, including for Omni questions that refer to audio. Each
multiple-choice question uses the video prefix available at its timestamp.
When a positive cutoff rounds down to zero sampled frames, the first frame is
already visible. Proactive polls each sampled frame in the annotated window.
The first affirmative trigger starts a fresh content query on the same clip.
A trigger within ±2 seconds of the target counts as on time. Answer accuracy
also requires the prediction to contain the target text. Both use all questions
as the denominator.

```bash
# One video with StreamKV's reference sampling and compression settings
bash run_methods.sh streamkv -- --dataset streamingbench_real --gpus 0 --max_samples 1

# Proactive Output, then rescore its saved predictions
python -m video_qa.run_eval --method streamkv --dataset streamingbench_proactive --sample_fps 0.5 --gpus 0 --max_samples 1
python -m video_qa.run_eval --method streamkv --dataset streamingbench_proactive --sample_fps 0.5 --max_samples 1 --only_eval
```

### Method launcher

Run multiple methods sequentially with the unified launcher:

```bash
# Default order: ReKV -> SuPr-KV -> StreamKV -> InfiniPot -> StreamingTOM -> LiveVLM.
bash run_methods.sh
# Select methods and their execution order.
bash run_methods.sh suprkv rekv
# Preview commands without loading models.
bash run_methods.sh --dry-run
# Apply CLI overrides to every selected method.
bash run_methods.sh rekv streamkv -- --max_samples 5 --gpus 0
```

Edit `default_methods` in [run_methods.sh](run_methods.sh) to change the default
order. Configure each method independently in its `rekv_args`, `suprkv_args`,
`streamkv_args`, `streamingtom_args`, `livevlm_args`, or `infinipot_args` array, including GPU selection, model,
dataset, sample limit, and method-specific parameters. Arguments after `--`
override the configured values for all selected methods. Each evaluation
(including merging and scoring) finishes before the next starts; a failure stops
the sequence and returns its exit code. The four original `run_<method>.sh`
scripts remain single-method shortcuts and accept their existing CLI overrides.

ReKV and SuPr-KV share the original ReKV sampling rules in
`video_qa/sampling.py`: regular videos use a fixed stride of
`int(round(source_fps) / sample_fps)`, and 1-FPS NPY videos use
`np.linspace(0, total - 1, int(total * sample_fps), dtype=int)`.
These frame selections also match Observation before its start-time/frame-count
filters. RVS questions use the original ReKV array boundary:
`video[:int(end_time * sample_fps)]`. Only newly visible sampled frames are
encoded between questions. Both methods read and encode one sampled frame at a
time, then answer using the resulting cache without a second timestamp
filter. The boundary is an array index, not a guarantee that source timestamps
are strictly less than the annotated `end_time`.

ReKV offline evaluation also reads and encodes one frame at a time, completing
the video before answering its questions. Neither ReKV evaluation entry point
materializes the whole video or question interval as a raw-frame array. This
aligns input buffering with SuPr-KV; ReKV still retains its full historical CPU
KV cache with the same `n_local` and retrieval settings. No SuPr-KV quantization,
pruning, eviction, or GPU cache budget is applied to ReKV. Historical KV RAM
therefore continues to grow with video length. Single-frame forwards can differ
slightly from batched forwards due to floating-point arithmetic.

For a local HTML experiment showing RVS sampled frames, last-32-token attention
importance and frame-conditional entropy, run `bash run_observation.sh` in the
`rekv` environment and open `http://127.0.0.1:8765`.
See [the observation guide](observation/README.md) for inputs and metric definitions.

```bash
# The number of processes utilized for parallel evaluation.
# One GPU per process for every method and model size.
num_chunks=8
gpus=0,1,2,3,4,5,6,7

# Supported model: llava_ov_0.5b llava_ov_7b llava_ov_72b video_llava_7b qwen2_5_vl_3b qwen2_5_vl_7b qwen2_5_vl_72b
model=llava_ov_0.5b

# Supported dataset: qaego4d egoschema cgbench mlvu activitynet_qa rvs_ego rvs_movie odvbench ovobench
#                    streamingbench_omni streamingbench_real streamingbench_sqa streamingbench_proactive
# MLVU has an extremely long video (~9hr). Remove it in the annotation file if your system doesn't have enough RAM.
dataset=qaego4d

python -m video_qa.run_eval \
    --gpus "$gpus" \
    --num_chunks $num_chunks \
    --model ${model} \
    --dataset ${dataset} \
    --sample_fps 0.5 \
    --n_local 15000 \
    --retrieve_size 64
```

Each completed prediction is flushed to `results.csv` in the run's result directory.
With multiple GPUs, live rows arrive in completion order. The launcher restores
annotation order before scoring.

To continue an interrupted run, repeat its command with `--resume` and keep
`progress.sqlite3` alongside the CSV. Use the same annotations, inference
options, and chunk count.

```bash
python -m video_qa.run_eval --method rekv --dataset streamingbench_real --sample_fps 0.5 --resume
# With the shell launcher, forward the flag after "--".
bash run_methods.sh rekv -- --resume
```

Resume skips completed videos and restores the video context for pending
questions. SuPrKV also replays earlier questions in a partially completed
offline or streaming video to restore retrieval history. Their saved answers
appear only once. If inference already finished, `--resume` goes straight to
scoring. Omit the flag for a fresh run. Existing CSVs from earlier versions
can still be scored with `--only_eval`.

Every eval worker loads its complete model on its local `cuda:0` using the shared
single-device loader. `--num_chunks` controls the process count (capped by the
number of selected videos); `--gpus` lists GPU IDs in worker order. For example:

```bash
# Worker 0 uses GPU 2; worker 1 uses GPU 5.
bash run_rekv.sh --num_chunks 2 --gpus 2,5
CUDA_VISIBLE_DEVICES=2,5 bash run_suprkv.sh --num_chunks 2
```

The launcher uses `--gpus` first, then `CUDA_VISIBLE_DEVICES`, then `0,1,...` when
neither is set. Extra GPU entries are unused; too few entries fail before workers
start. GPU UUIDs and MIG identifiers are also accepted. Eval uses local `cuda:0`;
select physical GPUs with the GPU list, not `--device cuda:N`. All model sizes,
including 72B, must fit on one GPU per worker; there is no automatic model sharding
or weight offload. Model-specific precision and attention implementations remain
unchanged. Set `--gpus` in each method's configuration array in `run_methods.sh`,
or pass a CLI override.

## Citation

```latex
@inproceedings{di2025rekv,
  title={Streaming Video Question-Answering with In-context Video KV-Cache Retrieval},
  author={Di, Shangzhe and Yu, Zhelun and Zhang, Guanghao and Li, Haoyuan and Cheng, Hao and Li, Bolin and He, Wanggui and Shu, Fangxun and Jiang, Hao and others},
  booktitle={ICLR},
  year={2025}
}
```

## Acknowledgements

Our code is based on [InfLLM](https://github.com/thunlp/InfLLM), [StreamingLLM](https://github.com/mit-han-lab/streaming-llm), and [Flash-VStream](https://github.com/IVGSZ/Flash-VStream).

## suprKV: Summary-guided progressive KV compression

The optional suprKV backend supports every model in `MODEL_PATHS`: OneVision, Video-LLaVA and Qwen2.5-VL. It uses one GPU-resident model for sequential encoding and QA, with no KV offload. It supports summary-scored, per-layer FP16/8/4/2-bit caches, token pruning, and frame eviction under a persistent-memory budget. See [usage, memory accounting, and tests](model/suprkv/README.md). Dataset evaluation uses `python -m video_qa.run_eval --method suprkv`; run `python -m video_qa.run_eval --help` for available options.

Run `bash run_suprkv.sh` with its configured sample limit, or evaluate all annotated RVS-Ego videos with `python -m video_qa.run_eval --method suprkv --model llava_ov_7b --dataset rvs_ego --num_chunks 1 --max_samples 0 --sample_fps 0.5 --retrieve_size 64 --budget_tokens 4096`. SuPr-KV shares ReKV's dataset, sampling, retrieval, sample-limit and worker arguments; `--budget_tokens` is a separate cache budget, not an alias for ReKV's `--n_local`. SuPr-KV supports the streaming `rvs_ego` and `rvs_movie` routes, with one main model per GPU worker and the same six CSV columns as ReKV stream output; method configuration and cache statistics are saved separately in `.stats.jsonl`. `SuPrKVStreamVQA` uses the shared `BaseVQA` and streaming traversal. All dataset routes share worker launch, result merging and scoring in `run_eval`, selecting an inference method via `--method`; use `--only_eval` to score existing results. For predictions only, run `python -m video_qa.suprkv_stream_vqa --anno_path data/rvs/ego/ego4d_oe.json --save_dir results/suprkv_stream`; this worker does not merge or score results.

To generate segment summaries with a separate small OneVision model, add
`--summarizer-model-path llava-hf/llava-onevision-qwen2-0.5b-ov-hf` (or a local model directory).
The main model still extracts scoring queries from the resulting text. The auxiliary model shares its device/dtype,
is loaded once per worker, and falls back to the main model once on recoverable summary failure.
Observation's **KV 压缩前后对照 → 摘要模型** offers the same option; ordinary observation is unchanged.


Offline evaluation also supports `mlvu`, `qaego4d`, `egoschema`, `activitynet_qa`, and `cgbench`, for example `python -m video_qa.run_eval --method suprkv --dataset qaego4d --max_samples 5`. `SuPrKVOfflineVQA` encodes every sampled frame and finalizes the last segment before answering all questions for that video. It preserves ReKV's open-ended and multiple-choice CSV fields, including question types, and writes the same separate cache statistics as the stream worker. For offline predictions only, run `python -m video_qa.suprkv_offline_vqa --anno_path data/qaego4d/test_mc.json --save_dir results/suprkv_offline`. Offline QA uses the shared open-question method and multiple-choice prompt construction: retrieval uses only the original question, multiple-choice generation includes the options and `Best option: (` prefix, and generation limits are 1024 tokens for open questions and 16 for choices. These per-question limits override the runtime's `--max_new_tokens` without changing stream defaults or video compression. Both methods use greedy generation and EOS stopping; decoding and nonempty answer parsing follow ReKV. SuPr-KV continues to mark empty multiple-choice answers incorrect.


## Qwen2.5-VL with all inference methods

All three methods (`native`, `rekv`, `suprkv`), on both offline and streaming
routes, accept `qwen2_5_vl_3b`, `qwen2_5_vl_7b`,
and `qwen2_5_vl_72b`. The presets load the corresponding
`Qwen/Qwen2.5-VL-{3B,7B,72B}-Instruct` checkpoint. Use `--model_path /path/to/checkpoint`
to load local weights while retaining the matching `--model` preset.

```bash
python -m video_qa.run_eval --method native --model qwen2_5_vl_7b \
    --dataset rvs_ego --max_samples 5
python -m video_qa.run_eval --method rekv --model qwen2_5_vl_7b \
    --dataset rvs_ego --max_samples 5 --n_local 15000
python -m video_qa.run_eval --method suprkv --model qwen2_5_vl_7b \
    --dataset rvs_ego --max_samples 5 --budget_tokens 8192
```

The ReKV adapter uses fixed 392×392 RGB frames and 196 visual tokens per sampled frame:
each frame is independently padded to one temporal patch by the Qwen video processor, and
retrieval/QA use ReKV's 1D RoPE relocation with Qwen's checkpoint frequencies.
ReKV requires `n_local >= 196` and automatically bounds encoding chunks by this window.

**Native SuPr-KV Qwen2.5-VL:** `suprkv` natively adapts Qwen2.5-VL's multimodal pipeline.
It uses the checkpoint's default `Qwen2_5_VLProcessor` (preserving dynamic aspect ratio and
default pixel limits) and merges consecutive pairs of sampled frames into native temporal patches
(`temporal_patch_size=2`; an odd trailing frame is flushed with single-frame padding at QA or
segment close without lookahead). On CUDA it loads in native `bfloat16` when supported and stops on
all checkpoint EOS token IDs. Video encoding, retrieval, QA (across dense, CUDA ragged, and packed
attention paths), and main-model summaries all use 3D M-RoPE with absolute timestamps on the
temporal axis (`tokens_per_second`) and native 2D `(h, w)` spatial coordinates; retrieved keys keep
their original 3D M-RoPE coordinates with zero re-rotation unless exceeding `max_position_embeddings`,
in which case only the temporal axis is compacted while spatial `(h, w)` remain unchanged. Both
scoring strategies (`summary`, `frame_mean_query`), compression granularities (`layer`, `head`),
`adaptive_retrieval`, and CPU offload are supported. An optional independent summary model still
uses the OneVision loader.

**Native Qwen2.5-VL:** `--method native` loads the original
`Qwen2_5_VLForConditionalGeneration` and calls its processor and `generate()`.
The checkpoint's dynamic spatial resizing, temporal patch merging, MRoPE, and
generation cache are preserved. It retains sampled RGB frames on CPU and processes
the complete visible video anew for each question, including native padding for
odd frame counts. Sampling is performed once by the shared benchmark sampler;
the processor receives the resulting FPS inferred from source timestamps (the
requested `--sample_fps` for a single frame). Question caches and RoPE deltas are
cleared between answers. Native visual token counts may differ from the fixed
196-token-per-frame retrieval adapters.

For direct Python use, set both fields:
`StreamingConfig(model_path='Qwen/Qwen2.5-VL-7B-Instruct', model_family='qwen2_5_vl')`.
All methods keep the model on one selected device; the 72B preset therefore requires
enough memory on that device. Eval assigns one GPU per worker via `--gpus` or
`CUDA_VISIBLE_DEVICES`. Native and SuPr-KV direct worker entry points additionally
accept `--device` for local single-device checks.

CPU regression tests use tiny randomly initialized models without downloads:
`python -m unittest discover -s tests -p 'test_qwen2_5_vl*.py' -v`.
The real ReKV ContextManager smoke test additionally requires CUDA.

## Original language-model inference and method extensions

Use `--method native` for full-context inference with the original language model.
For OneVision and Video-LLaVA, this is a baseline for the **LLM processing stage**: frame sampling, vision encoder,
visual token pooling and prompts remain the same as the existing model adapters.
The decoder is loaded from the original model class with no ReKV/SuPr-KV attention
patch, retrieval, quantization, token pruning or cache eviction. Qwen2.5-VL uses its
original multimodal processor and full generation model as described above.
All presets in `video_qa/model_paths.py` support native inference.

```bash
# Offline benchmark, first five videos
python -m video_qa.run_eval --method native --model llava_ov_7b \
    --dataset qaego4d --sample_fps 0.5 --max_samples 5

# Streaming benchmark: only frames visible at each question's cutoff
python -m video_qa.run_eval --method native --model llava_ov_7b \
    --dataset rvs_ego --sample_fps 0.5 --max_samples 5

# Predictions only, without merging or invoking a scorer
python -m video_qa.native_offline_vqa --model llava_ov_7b \
    --anno_path data/qaego4d/test_mc.json --save_dir results/native_test
```

For OneVision and Video-LLaVA, visual features are encoded once per sampled
frame; Qwen2.5-VL reprocesses the visible sampled video per question. Each question prefills the
complete visible video prefix and its question from scratch, then generates greedily
with the model's native KV cache and EOS stopping. Question/answer tokens are never
carried into another question. Streaming uses the same `int(end_time * sample_fps)`
sampled-array boundary as the other methods, including repeated and zero cutoffs.
Full context increases memory use with video length; this path does not silently
truncate frames or switch to a compressed method.

Native results go to `results/native/<model>/<dataset>/fps_<fps>` (with the usual
`/samples_<N>` suffix). They contain the shared QA fields without retrieval columns.
`--model_path` can select local weights; `--device cpu` is available in direct worker
entry points for small-model checks. Native `--max_new_tokens` overrides all answer limits; otherwise the defaults
are 1024 for offline open answers, 256 for streaming open answers and 16 for choices.
Retrieval and compression options such as `--retrieve_size`, `--n_local` and
`--budget_tokens` are rejected for native inference. Existing ReKV and SuPr-KV
commands, result directories and CSV metadata remain supported.

The extension points are:

- `video_qa/base.py`: common prompts, answer records, CSV output and worker setup.
- `video_qa/flows.py`: shared offline/streaming traversal and frame boundaries.
- `video_qa/methods/`: method-owned CLI options, validation, lazy model loading,
  resource cleanup and result layout. GPU assignment is shared in `run_eval` and
  single-device model loading in `model/loading.py`. Register a method in
  `METHODS`; the launcher and base worker need no new method branches.
- Method entry points combine an offline/streaming flow with lifecycle hooks:
  `start_video`, `consume_frame`, optional `finish_encoding` and `finish_video`.
  A runtime supplies `get_prompt` and `question_answering`; methods can override
  the QA hook when their streaming API has different semantics.
- `model/video_backbone.py`: shared model-family prompts and visual feature extraction.
  `model/native/runtime.py` owns full-context LLM prefill and generation.

A new method implements the `Method` interface in `video_qa/methods/common.py`,
registers its instance, and supplies `<method>_offline_vqa` and `<method>_stream_vqa`
entry points (or overrides `solver`). Its `analyzer_kwargs` can add method-specific
record metadata without introducing retrieval assumptions into `BaseVQA`.
