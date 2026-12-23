#!/usr/bin/env bash
set -euo pipefail

# 默认执行顺序：可删除不需要的方法，或调整顺序。
default_methods=(rekv suprkv streamkv infinipot streamingtom livevlm mukv hermes)
# 默认数据集顺序：可配置一个或多个数据集，按顺序执行。
# 可用数据集: mlvu qaego4d egoschema activitynet_qa rvs_ego rvs_movie cgbench odvbench ovobench
#             streamingbench_omni streamingbench_real streamingbench_sqa streamingbench_proactive
default_datasets=(egoschema)

# 各方法独立配置。可分别修改 GPU、模型及方法专属参数。
# 数据集由顶部的 default_datasets 或命令行 -d/--dataset/--datasets 统一指定。
# --max_samples 0 表示全量评估；每个 worker 使用一张 GPU。
# GPU 默认继承 CUDA_VISIBLE_DEVICES，否则使用 GPU 1。
rekv_args=(
    --gpus "${CUDA_VISIBLE_DEVICES:-1}"
    --num_chunks 1
    --max_samples 0
    --model llava_ov_7b
    --sample_fps 0.5
    --n_local 15000
    --retrieve_size 64
)

suprkv_args=(
    --gpus "${CUDA_VISIBLE_DEVICES:-1}"
    --num_chunks 1
    --max_samples 0
    --model llava_ov_7b
    --sample_fps 0.5
    --retrieve_size 64
    --budget_tokens 8192
    --max_segment_frames 32
    --recent_frames 2
    --min_segment_frames 4
    --scoring_strategy frame_mean_query
    --scoring_scope frame
    --frame-score-batch-size 8
    --summary_max_new_tokens 128
    --max_new_tokens 256
    --compression-granularity head
)

streamkv_args=(
    --gpus "${CUDA_VISIBLE_DEVICES:-1}"
    --model llava_ov_7b
    --num_chunks 1
    --sample_fps 0.5
    --segment_mode semantic
    --min_segment_size 4
    --max_segment_size 64
    --segment_theta 0.99
    --use_segment_summary true
    --n_local 15000
    --compression_ratio 0.6
    --compress_temp 1
    --retrieve_size 64
    --retrieve_temp 0.5
    --retrieve_local true
    --retrieve_local_size 8
    --max_samples 0
)

streamingtom_args=(
    --gpus "${CUDA_VISIBLE_DEVICES:-1}"
    --model llava_ov_7b
    --num_chunks 1
    --max_samples 0
)

livevlm_args=(
    --gpus "${CUDA_VISIBLE_DEVICES:-1}"
    --model llava_ov_7b
    --num_chunks 1
    --sample_fps 0.5
    --clip_frame_num 32
    --cache_size 12000
    --recent_frames 2
    --scatter_ratio 0.5
    --chunk_size 16
    --retr_ratio 0.4
    --max_samples 0
)

infinipot_args=(
    --gpus "${CUDA_VISIBLE_DEVICES:-1}"
    --model llava_ov_7b
    --num_chunks 1
    --sample_fps 2
    --block_size 31
    --compress_frame_num 21
    --compression_method infinipot-v
    --max_frames_num 768
    --tar_ratio 0.5
    --query_ratio 0.25
    --max_samples 0
)

mukv_args=(
    --gpus "${CUDA_VISIBLE_DEVICES:-1}"
    --model llava_ov_7b
    --num_chunks 1
    --sample_fps 0.5
    --retrieve_size 64
    --granularities 49,196,784
    --granularity_topks 20,32,12
    --encode_chunk_size 64
    --enable_compression true
    --keep_ratio_49 0.1
    --keep_ratio_196 0.1
    --keep_ratio_784 0.8
    --importance_method attention_fft_weighted
    --dedup_enabled false
    --dedup_threshold 0.90
    --fft_enabled true
    --fft_method fft
    --attention_weight_49 0.5
    --attention_weight_196 0.7
    --attention_weight_784 0.8
    --attention_layer_strategy last
    --use_unified_layer false
    --enable_rerank true
    --rerank_alpha 0.3
    --rerank_beta 0.3
    --rerank_top_n 5
    --rerank_reverse false
    --max_samples 0
)

hermes_args=(
    --gpus "${CUDA_VISIBLE_DEVICES:-1}"
    --model llava_ov_7b
    --num_chunks 1
    --sample_fps 0.5
    --kv_size 6000
    --encode_chunk_size 16
    --short_term_ratio 0.1
    --long_term_ratio 0.3
    --max_samples 0
)

usage() {
    cat <<'EOF'
用法: bash run_methods.sh [--dry-run] [-d|--dataset|--datasets 数据集 ...] [方法 ...] [-- 评估参数 ...]

方法: rekv suprkv streamkv infinipot streamingtom livevlm mukv hermes
数据集: mlvu qaego4d egoschema activitynet_qa rvs_ego rvs_movie cgbench odvbench ovobench
        streamingbench_omni streamingbench_real streamingbench_sqa streamingbench_proactive

不指定方法时，按照脚本顶部 default_methods 的顺序执行。
不指定数据集时，按照脚本顶部 default_datasets 的顺序执行。
可通过 -d / --dataset / --datasets 指定一个或多个数据集（支持逗号分隔、空格分隔或重复指定）。
各方法的参数在对应的 *_args 数组中独立设置。
-- 后的参数覆盖本次所有选中方法的配置。
--dry-run 只打印命令，不启动评估。任一任务失败时停止执行。

示例:
  bash run_methods.sh
  bash run_methods.sh suprkv rekv
  bash run_methods.sh -d egoschema,mlvu suprkv rekv
  bash run_methods.sh --datasets egoschema rvs_ego suprkv -- --max_samples 5 --gpus 0
  bash run_methods.sh --dry-run
  bash run_methods.sh rekv streamkv -- --max_samples 5 --gpus 0
EOF
}

is_valid_dataset() {
    case "$1" in
        mlvu|qaego4d|egoschema|activitynet_qa|rvs_ego|rvs_movie|cgbench|odvbench|ovobench|\
        streamingbench_omni|streamingbench_real|streamingbench_sqa|streamingbench_proactive)
            return 0 ;;
        *)
            return 1 ;;
    esac
}

add_datasets() {
    local raw="$1"
    if [[ -z "$raw" ]]; then
        printf '数据集不能为空\n' >&2
        usage >&2
        exit 2
    fi
    if [[ "$raw" == *, ]]; then
        printf '数据集列表中包含空项: %s\n' "$raw" >&2
        usage >&2
        exit 2
    fi
    local item
    local -a items=()
    IFS=',' read -r -a items <<< "$raw"
    for item in "${items[@]}"; do
        if [[ -z "$item" ]]; then
            printf '数据集列表中包含空项: %s\n' "$raw" >&2
            usage >&2
            exit 2
        fi
        datasets+=("$item")
    done
}

methods=()
datasets=()
dry_run=false
while (($#)); do
    case "$1" in
        --dry-run) dry_run=true ;;
        -h|--help) usage; exit 0 ;;
        -d|--dataset|--datasets)
            opt="$1"
            if (($# < 2)) || [[ "$2" == -* ]]; then
                printf '选项 %s 需要指定数据集\n' "$opt" >&2
                usage >&2
                exit 2
            fi
            shift
            add_datasets "$1"
            while (($# >= 2)) && is_valid_dataset "$2"; do
                shift
                datasets+=("$1")
            done
            ;;
        --dataset=*|--datasets=*)
            add_datasets "${1#*=}"
            ;;
        -d*)
            add_datasets "${1#-d}"
            ;;
        --) shift; break ;;
        rekv|suprkv|streamkv|infinipot|streamingtom|livevlm|mukv|hermes) methods+=("$1") ;;
        *) printf '未知方法或选项: %s\n' "$1" >&2; usage >&2; exit 2 ;;
    esac
    shift
done
if ((${#methods[@]} == 0)); then
    methods=("${default_methods[@]}")
fi

# 检查 -- 之后是否已传入 --dataset，兼容旧的透传覆盖用法。
cli_dataset_override=false
override_dataset=""
override_args=("$@")
for ((i = 0; i < ${#override_args[@]}; i++)); do
    arg="${override_args[i]}"
    if [[ "$arg" == "--dataset" ]]; then
        cli_dataset_override=true
        if ((i + 1 < ${#override_args[@]})); then
            override_dataset="${override_args[i+1]}"
        fi
    elif [[ "$arg" == --dataset=* ]]; then
        cli_dataset_override=true
        override_dataset="${arg#--dataset=}"
    fi
done

if ((${#datasets[@]} > 0)) && [[ "$cli_dataset_override" == true ]]; then
    printf '不能同时通过 -d/--dataset/--datasets 和 -- 后的 --dataset 指定数据集\n' >&2
    exit 2
fi

if [[ "$cli_dataset_override" == true ]]; then
    datasets=("")
elif ((${#datasets[@]} == 0)); then
    datasets=("${default_datasets[@]}")
fi

# 在启动任何评估之前检查完整方法与数据集列表。
for method in "${methods[@]}"; do
    case "$method" in
        rekv|suprkv|streamkv|infinipot|streamingtom|livevlm|mukv|hermes) ;;
        *) printf '未知方法: %s\n' "$method" >&2; exit 2 ;;
    esac
done
if [[ "$cli_dataset_override" == false ]]; then
    if ((${#datasets[@]} == 0)); then
        printf '未指定数据集：请在 default_datasets 中配置或使用 -d/--dataset 指定\n' >&2
        exit 2
    fi
    for dataset in "${datasets[@]}"; do
        if ! is_valid_dataset "$dataset"; then
            printf '未知数据集: %s\n' "$dataset" >&2
            exit 2
        fi
    done
fi

# 数据和模型路径相对于仓库根目录解析，支持从任意目录启动。
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir"

for dataset in "${datasets[@]}"; do
    for method in "${methods[@]}"; do
        case "$method" in
            rekv) args=("${rekv_args[@]}") ;;
            suprkv) args=("${suprkv_args[@]}") ;;
            streamkv) args=("${streamkv_args[@]}") ;;
            streamingtom) args=("${streamingtom_args[@]}") ;;
            livevlm) args=("${livevlm_args[@]}") ;;
            infinipot) args=("${infinipot_args[@]}") ;;
            mukv) args=("${mukv_args[@]}") ;;
            hermes) args=("${hermes_args[@]}") ;;
        esac
        if [[ -n "$dataset" ]]; then
            command=(python -m video_qa.run_eval --method "$method" "${args[@]}" --dataset "$dataset" "$@")
            label="$method [$dataset]"
        else
            command=(python -m video_qa.run_eval --method "$method" "${args[@]}" "$@")
            label="$method${override_dataset:+ [$override_dataset]}"
        fi
        # 保留原 ReKV 脚本的 CUDA 设备排序设置，仅作用于该方法。
        if [[ "$method" == rekv ]]; then
            command=(env CUDA_DEVICE_ORDER=PCI_BUS_ID "${command[@]}")
        fi
        printf '\n>>> %s\n' "$label"
        printf ' %q' "${command[@]}"
        printf '\n'
        if [[ "$dry_run" == true ]]; then
            continue
        fi
        if "${command[@]}"; then
            printf '<<< %s 完成\n' "$label"
        else
            status=$?
            printf '任务 %s 失败（退出码 %s），停止后续执行。\n' "$label" "$status" >&2
            exit "$status"
        fi
    done
done
