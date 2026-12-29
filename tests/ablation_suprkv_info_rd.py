"""4-GPU parallel 2x2 factorial ablation of Dual-Level CPIB-RD SuPr-KV on labelled EgoSchema Subset.

Compares against the uncompressed full-KV oracle across budgets (e.g. 2048 and 4096 tokens):
  - B0 (Baseline): scoring_strategy='frame_mean_query', rate_policy='legacy'
  - S1 (+Stage 1): scoring_strategy='frame_info_nucleus', rate_policy='legacy'
  - S2 (+Stage 2): scoring_strategy='frame_mean_query', rate_policy='info_bottleneck'
  - S1_S2 (Full B): scoring_strategy='frame_info_nucleus', rate_policy='info_bottleneck'
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

from model.suprkv.attention import RetrieveLayer
from model.suprkv.onevision import OneVisionEngine
from model.suprkv.runtime import StreamingConfig
from model.video_backbone import question_prompt
from observation.data import EgoSchemaDataset, decode_frames
from observation.engine import greedy_token_ids
from video_qa.model_paths import MODEL_PATHS


CHOICE_LETTERS = ('A', 'B', 'C', 'D', 'E')

VARIANTS = (
    ('B0_baseline', dict(scoring_strategy='frame_mean_query', rate_policy='legacy')),
    ('S1_info_nucleus', dict(scoring_strategy='frame_info_nucleus', rate_policy='legacy')),
    ('S2_ib_convex_hull', dict(scoring_strategy='frame_mean_query', rate_policy='info_bottleneck')),
    ('S1_S2_full_cpib_rd', dict(scoring_strategy='frame_info_nucleus', rate_policy='info_bottleneck')),
)


def format_mcqa(question: str, options: list[str]) -> tuple[str, str]:
    formatted_choices = '\n'.join(f'({CHOICE_LETTERS[i]}) {opt}' for i, opt in enumerate(options))
    formatted_q = f'Question: {question}\nOptions:\n{formatted_choices}\nOnly give the best option.'
    prompt = question_prompt('onevision', formatted_q, mc=True)
    return question, prompt


def extract_pred_letter(text: str) -> str:
    s = text.strip()
    if not s:
        return ''
    if ')' in s:
        idx = s.index(')')
        return s[idx - 1:idx] if idx > 0 else s[0]
    return s[0]


@torch.inference_mode()
def evaluate_qa_with_logits(engine: OneVisionEngine, question: str, prompt: str,
                            letter_ids: torch.Tensor, gold_idx: int, max_new_tokens: int = 16):
    """Run exact production OneVisionEngine retrieval + prefill + greedy decode, plus decision log-probs."""
    snapshot = engine.cache.acquire_snapshot(1, engine.cache.last_timestamp)
    try:
        qa_budget = engine._qa_budget_tokens(snapshot)
        rotary_tables = {}
        hits = set()
        head_activations = {}
        ids = engine._question_ids(question).to(engine.device)
        prompt_ids = engine._question_ids(prompt)
        max_pos = getattr(engine.decoder.config, 'max_position_embeddings', None)
        qa_reserved = max(ids.shape[-1], prompt_ids.shape[-1]) + max_new_tokens
        contexts = [
            RetrieveLayer(
                snapshot, layer, engine.config['topk'], hits, None,
                rotary_tables=rotary_tables,
                max_position_embeddings=max_pos,
                qa_reserved_tokens=qa_reserved,
                head_activations=head_activations,
                budget_tokens=qa_budget,
            )
            for layer in range(len(engine.decoder.layers))
        ]
        qa_prefix_tokens = None
        if qa_budget is not None:
            sink_length = snapshot.sink[0][0].shape[1]
            protected = set(snapshot.recent_ids)
            recent_tokens = sum(f.token_count for f in snapshot.frames if f.frame_id in protected)
            qa_prefix_tokens = max(qa_budget, sink_length + recent_tokens) + max(ids.shape[-1], prompt_ids.shape[-1])
        engine._set_window('qa', max_new_tokens=max_new_tokens, qa_prefix_tokens=qa_prefix_tokens)
        result = engine.decoder(input_ids=ids, past_key_values=contexts, use_cache=True, return_dict=True)
        past = result.past_key_values
        del result, contexts, rotary_tables
        engine.cache.record_activation(1, hits, head_activations=head_activations)
    finally:
        engine.cache.release_snapshot(1)
        del snapshot

    output = engine.decoder(input_ids=prompt_ids.to(engine.device), past_key_values=past, use_cache=True, return_dict=True)
    del past

    # Exact FP32 LM-head projection at the `Best option: (` decision position.
    last_h = output.last_hidden_state[0, -1].float()
    lm_w = engine.model.lm_head.weight.float()
    lm_b = None if engine.model.lm_head.bias is None else engine.model.lm_head.bias.float()
    vocab_logits = torch.nn.functional.linear(last_h, lm_w, lm_b)
    vocab_logp = torch.log_softmax(vocab_logits, dim=-1)
    opt_logits = vocab_logits.index_select(0, letter_ids)
    opt_logp = torch.log_softmax(opt_logits, dim=-1)
    opt_vals = opt_logp.cpu().tolist()
    opt_pred = int(np.argmax(opt_vals))
    margin = float(opt_vals[gold_idx] - max(v for i, v in enumerate(opt_vals) if i != gold_idx))

    tokens, _ = greedy_token_ids(
        engine.decoder, engine.model.lm_head, output,
        max_new_tokens, engine._stop_token_ids(), engine.check_cancel,
    )
    ans_text = engine.tokenizer.decode(
        tokens, skip_special_tokens=True,
        spaces_between_special_tokens=False, clean_up_tokenization_spaces=True,
    )
    pred_letter = extract_pred_letter(ans_text)
    gen_correct = bool(pred_letter == CHOICE_LETTERS[gold_idx])
    return dict(
        vocab_logp=vocab_logp,
        opt_logp=opt_logp,
        opt_pred=opt_pred,
        opt_correct=bool(opt_pred == gold_idx),
        gen_pred_letter=pred_letter,
        gen_answer=ans_text.strip(),
        gen_correct=gen_correct,
        margin=margin,
        retrieved_frames=len(hits),
    )


def summarize_cache_diagnostics(engine: OneVisionEngine, stage1_counts: list[int]) -> dict:
    cache = engine.cache
    stats = engine.stats()
    diag = cache.rate_table_diagnostics(max_frames=512)
    recent = set(cache.recent_ids)
    non_recent_frames = [f for fid, f in cache.frames.items() if fid not in recent and f.closed]

    # Effective average bit-width per (layer, head) across resident non-recent frames (counting evicted 0-bit heads as 0).
    head_eff_bits = []
    if non_recent_frames:
        num_l = len(cache.sink)
        for l_idx in range(num_l):
            h_cnt = cache.sink[l_idx][0].shape[0]
            for h_idx in range(h_cnt):
                b_vals = [f.layers[l_idx].head_bit_widths()[h_idx] for f in non_recent_frames]
                head_eff_bits.append(float(np.mean(b_vals)))
    cross_head_bit_std = float(np.std(head_eff_bits)) if head_eff_bits else 0.0
    cross_head_bit_min = float(np.min(head_eff_bits)) if head_eff_bits else 0.0
    cross_head_bit_max = float(np.max(head_eff_bits)) if head_eff_bits else 0.0

    arr_s1 = np.asarray(stage1_counts, dtype=np.float64) if stage1_counts else np.zeros((1,), dtype=np.float64)
    return dict(
        persistent_bytes=int(cache.persistent_bytes()),
        budget_bytes=int(cache.budget),
        within_budget=bool(cache.persistent_bytes() <= cache.budget),
        resident_frames=len(cache.frames),
        evicted_frames=int(cache.counts.get('evicted_frames', 0)),
        evicted_head_frames=int(cache.counts.get('evicted_head_frames', 0)),
        compressions=int(cache.counts.get('compressions', 0)),
        stage1_kept_mean=float(arr_s1.mean()),
        stage1_kept_std=float(arr_s1.std()),
        stage1_kept_min=int(arr_s1.min()),
        stage1_kept_max=int(arr_s1.max()),
        cross_head_bit_std=cross_head_bit_std,
        cross_head_bit_range=[round(cross_head_bit_min, 3), round(cross_head_bit_max, 3)],
        hull_skips=int(diag['hull_skips']) if diag is not None and 'hull_skips' in diag else 0,
        bit_distribution=diag['bit_distribution'] if diag is not None else dict(cache._head_bits),
        encode_seconds=float(stats.get('encode_seconds', 0.0)),
        score_compress_seconds=float(stats.get('score_compress_seconds', 0.0)),
    )


def worker_process(gpu_id: str, video_ids: list[str], budgets: list[int],
                   sample_fps: float, model_name: str, out_path: str):
    os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu_id)
    device = 'cuda:0'
    torch.cuda.set_device(device)

    dataset = EgoSchemaDataset(Path('data/egoschema'))
    records = dataset.records()
    model_path = MODEL_PATHS[model_name]

    # Bootstrap shared model & processor once on this worker GPU.
    init_cfg = asdict(StreamingConfig(
        model_path=model_path, device=device, budget_tokens=max(budgets),
        qa_budget_tokens=max(budgets), recent_frames=2, topk=64,
        scoring_strategy='frame_mean_query', scoring_scope='frame',
        compression_granularity='head', distortion_exponent=1.25,
        novelty_clamp=4.0, novelty_power=1.0, max_new_tokens=16,
    ))
    base_engine = OneVisionEngine(init_cfg)
    shared_model, shared_processor = base_engine.model, base_engine.processor
    del base_engine
    torch.cuda.empty_cache()

    letter_ids = torch.tensor(
        [shared_processor.tokenizer.encode(ch, add_special_tokens=False)[0] for ch in CHOICE_LETTERS],
        dtype=torch.long, device=device,
    )

    decode_params = dict(sample_fps=sample_fps, start_time=0.0, max_frames=None)
    per_video_results = []

    for v_idx, vid in enumerate(video_ids):
        t0 = time.monotonic()
        rec = records[vid]
        gold = int(rec['answer'])
        q_raw, q_prompt = format_mcqa(rec['question'], list(rec['option']))
        images, frames, meta = decode_frames(dataset.video_path(vid), decode_params, None)

        # 1. Uncompressed Full-KV Oracle pass (exact full history, no pruning/quantization).
        oracle_cfg = dict(
            init_cfg,
            compression_enabled=False,
            budget_tokens=max(65536, len(frames) * 256),
            qa_budget_tokens=max(65536, len(frames) * 256),
            topk=max(64, len(frames) + 4),
        )
        oracle_engine = OneVisionEngine(oracle_cfg, model=shared_model, processor=shared_processor)
        for img, fr in zip(images, frames, strict=True):
            oracle_engine.append_frame(img, fr['timestamp'])
        oracle_engine.close_segment(return_stats=False)
        oracle_qa = evaluate_qa_with_logits(oracle_engine, q_raw, q_prompt, letter_ids, gold)
        full_vocab_logp = oracle_qa.pop('vocab_logp')
        full_vocab_p = full_vocab_logp.exp()
        full_opt_logp = oracle_qa.pop('opt_logp')
        full_opt_p = full_opt_logp.exp()
        del oracle_engine

        runs = {}
        for budget in budgets:
            budget_runs = {}
            for var_name, var_overrides in VARIANTS:
                cfg_obj = StreamingConfig(
                    model_path=model_path,
                    device=device,
                    budget_tokens=budget,
                    qa_budget_tokens=budget,
                    recent_frames=2,
                    topk=64,
                    scoring_scope='frame',
                    compression_granularity='head',
                    distortion_exponent=1.25,
                    novelty_clamp=4.0,
                    novelty_power=1.0,
                    max_new_tokens=16,
                    **var_overrides,
                )
                engine = OneVisionEngine(asdict(cfg_obj), model=shared_model, processor=shared_processor)
                stage1_counts = []
                enc_t0 = time.monotonic()
                for img, fr in zip(images, frames, strict=True):
                    fid = engine.cache.next_id
                    engine.append_frame(img, fr['timestamp'])
                    committed = engine.cache.frames.get(fid)
                    if committed is not None:
                        for l_entry in committed.layers:
                            if l_entry.high_offsets is not None:
                                stage1_counts.extend(
                                    b - a for a, b in zip(l_entry.high_offsets, l_entry.high_offsets[1:])
                                )
                            else:
                                stage1_counts.append(int(l_entry.high_indices.numel()))
                engine.close_segment(return_stats=False)
                wall_enc = time.monotonic() - enc_t0

                diag_summary = summarize_cache_diagnostics(engine, stage1_counts)
                diag_summary['wall_encode_seconds'] = round(wall_enc, 4)

                qa_res = evaluate_qa_with_logits(engine, q_raw, q_prompt, letter_ids, gold)
                comp_vocab_logp = qa_res.pop('vocab_logp')
                comp_opt_logp = qa_res.pop('opt_logp')

                kl_vocab = float((full_vocab_p * (full_vocab_logp - comp_vocab_logp)).sum().clamp(min=0.0).item())
                kl_opt5 = float((full_opt_p * (full_opt_logp - comp_opt_logp)).sum().clamp(min=0.0).item())
                qa_res['kl_vocab_nats'] = round(kl_vocab, 6)
                qa_res['kl_opt5_nats'] = round(kl_opt5, 6)
                qa_res['diagnostics'] = diag_summary
                budget_runs[var_name] = qa_res
                del engine
            runs[str(budget)] = budget_runs

        del full_vocab_logp, full_vocab_p, full_opt_logp, full_opt_p, images
        torch.cuda.empty_cache()

        per_video_results.append(dict(
            video_id=vid,
            gold_idx=gold,
            gold_letter=CHOICE_LETTERS[gold],
            processed_frames=meta['processed_frames'],
            duration_s=round(meta['source_duration'], 2),
            oracle=oracle_qa,
            budgets=runs,
        ))
        print(
            f'[GPU {gpu_id}] ({v_idx + 1}/{len(video_ids)}) {vid} ({meta["processed_frames"]}f) '
            f'done in {time.monotonic() - t0:.1f}s',
            flush=True,
        )
        tmp_path = f'{out_path}.tmp'
        Path(tmp_path).write_text(json.dumps(per_video_results, indent=2, ensure_ascii=False))
        os.replace(tmp_path, out_path)

    Path(out_path).write_text(json.dumps(per_video_results, indent=2, ensure_ascii=False))


def aggregate_results(all_videos: list[dict], budgets: list[int]) -> dict:
    n = len(all_videos)
    oracle_gen_acc = 100.0 * sum(v['oracle']['gen_correct'] for v in all_videos) / max(n, 1)
    oracle_opt_acc = 100.0 * sum(v['oracle']['opt_correct'] for v in all_videos) / max(n, 1)
    oracle_margin = float(np.mean([v['oracle']['margin'] for v in all_videos]))

    summary = dict(
        num_videos=n,
        mean_frames=float(np.mean([v['processed_frames'] for v in all_videos])),
        oracle=dict(
            gen_acc_pct=round(oracle_gen_acc, 2),
            opt_acc_pct=round(oracle_opt_acc, 2),
            mean_margin=round(oracle_margin, 4),
        ),
        by_budget={},
    )
    for budget in budgets:
        b_key = str(budget)
        b_table = {}
        for var_name, _ in VARIANTS:
            rows = [v['budgets'][b_key][var_name] for v in all_videos]
            diags = [r['diagnostics'] for r in rows]
            b_table[var_name] = dict(
                gen_acc_pct=round(100.0 * sum(r['gen_correct'] for r in rows) / max(n, 1), 2),
                opt_acc_pct=round(100.0 * sum(r['opt_correct'] for r in rows) / max(n, 1), 2),
                oracle_agreement_pct=round(
                    100.0 * sum(r['opt_pred'] == v['oracle']['opt_pred'] for r, v in zip(rows, all_videos)) / max(n, 1),
                    2,
                ),
                mean_kl_opt5_nats=round(float(np.mean([r['kl_opt5_nats'] for r in rows])), 5),
                median_kl_opt5_nats=round(float(np.median([r['kl_opt5_nats'] for r in rows])), 5),
                mean_kl_vocab_nats=round(float(np.mean([r['kl_vocab_nats'] for r in rows])), 5),
                mean_margin=round(float(np.mean([r['margin'] for r in rows])), 4),
                stage1_kept_tokens_mean=round(float(np.mean([d['stage1_kept_mean'] for d in diags])), 2),
                stage1_kept_tokens_std=round(float(np.mean([d['stage1_kept_std'] for d in diags])), 2),
                resident_frames_mean=round(float(np.mean([d['resident_frames'] for d in diags])), 2),
                cross_head_bit_std_mean=round(float(np.mean([d['cross_head_bit_std'] for d in diags])), 3),
                total_hull_skips=int(sum(d['hull_skips'] for d in diags)),
                all_within_budget=bool(all(d['within_budget'] for d in diags)),
                mean_persistent_mib=round(float(np.mean([d['persistent_bytes'] / (1024 ** 2) for d in diags])), 2),
                mean_wall_encode_s=round(float(np.mean([d['wall_encode_seconds'] for d in diags])), 3),
            )
        summary['by_budget'][b_key] = b_table
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--num-videos', type=int, default=60)
    parser.add_argument('--seed', type=int, default=2024)
    parser.add_argument('--gpus', type=str, default='0,1,2,3')
    parser.add_argument('--budgets', type=int, nargs='+', default=[2048, 4096])
    parser.add_argument('--sample-fps', type=float, default=0.5)
    parser.add_argument('--model', type=str, default='llava_ov_7b')
    parser.add_argument('--output', type=str, required=True)
    parser.add_argument('--shard-index', type=int, default=None,
                        help='Optional subset filter cohort[shard_index::shard_mod] before distributing across --gpus.')
    parser.add_argument('--shard-mod', type=int, default=None)
    parser.add_argument('--resume-from', type=str, nargs='*', default=None,
                        help='Optional prior JSON report(s) whose completed videos should be reused and skipped.')
    parser.add_argument('--worker-videos-json', type=str, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()

    out_file = Path(args.output).resolve()
    out_file.parent.mkdir(parents=True, exist_ok=True)

    if args.worker_videos_json is not None:
        vids = json.loads(Path(args.worker_videos_json).read_text())
        gpu_label = os.environ.get('CUDA_VISIBLE_DEVICES', '0')
        worker_process(gpu_label, vids, args.budgets, args.sample_fps, args.model, str(out_file))
        return

    gpus = [g.strip() for g in args.gpus.split(',') if g.strip()]
    dataset = EgoSchemaDataset(Path('data/egoschema'))
    cohort = dataset.cohort(evaluation=args.num_videos, calibration=0, seed=args.seed)['evaluation']
    if args.shard_index is not None and args.shard_mod is not None:
        cohort = cohort[args.shard_index::args.shard_mod]

    precompleted_map = {}
    if args.resume_from:
        cohort_set = set(cohort)
        for rf in args.resume_from:
            raw = json.loads(Path(rf).read_text())
            items = raw['videos'] if isinstance(raw, dict) and 'videos' in raw else raw
            for item in items:
                if item['video_id'] in cohort_set:
                    precompleted_map[item['video_id']] = item

    todo_cohort = [vid for vid in cohort if vid not in precompleted_map]
    shards = [todo_cohort[i::len(gpus)] for i in range(len(gpus))]

    if len(gpus) == 1:
        part_path = str(out_file) + '.part0.json'
        env = os.environ.copy()
        env['CUDA_VISIBLE_DEVICES'] = gpus[0]
        vids_file = f'{out_file}.vids0.json'
        Path(vids_file).write_text(json.dumps(shards[0]))
        try:
            subprocess.run(
                [
                    sys.executable, '-m', 'tests.ablation_suprkv_info_rd',
                    '--worker-videos-json', vids_file,
                    '--budgets', *(str(b) for b in args.budgets),
                    '--sample-fps', str(args.sample_fps),
                    '--model', args.model,
                    '--output', part_path,
                ],
                env=env, check=True,
            )
        finally:
            Path(vids_file).unlink(missing_ok=True)
        part_files = [part_path]
    else:
        procs = []
        part_files = []
        vids_files = []
        try:
            for idx, (gpu, shard) in enumerate(zip(gpus, shards)):
                if not shard:
                    continue
                part_path = f'{out_file}.part{idx}.json'
                vids_file = f'{out_file}.vids{idx}.json'
                Path(vids_file).write_text(json.dumps(shard))
                part_files.append(part_path)
                vids_files.append(vids_file)
                env = os.environ.copy()
                env['CUDA_VISIBLE_DEVICES'] = gpu
                p = subprocess.Popen(
                    [
                        sys.executable, '-m', 'tests.ablation_suprkv_info_rd',
                        '--worker-videos-json', vids_file,
                        '--budgets', *(str(b) for b in args.budgets),
                        '--sample-fps', str(args.sample_fps),
                        '--model', args.model,
                        '--output', part_path,
                    ],
                    env=env,
                )
                procs.append(p)
            codes = [p.wait() for p in procs]
            if any(c != 0 for c in codes):
                raise RuntimeError(f'Worker exit codes: {codes}')
        finally:
            for vf in vids_files:
                Path(vf).unlink(missing_ok=True)

    all_videos = list(precompleted_map.values())
    for pf in part_files:
        all_videos.extend(json.loads(Path(pf).read_text()))
        Path(pf).unlink(missing_ok=True)
    order_map = {vid: i for i, vid in enumerate(cohort)}
    all_videos.sort(key=lambda item: order_map[item['video_id']])

    report = dict(
        protocol=dict(
            dataset='EgoSchema_Subset_500',
            num_videos=args.num_videos,
            seed=args.seed,
            model=args.model,
            sample_fps=args.sample_fps,
            budgets=args.budgets,
            recent_frames=2,
            scoring_scope='frame',
            compression_granularity='head',
            gpus=gpus,
        ),
        summary=aggregate_results(all_videos, args.budgets),
        videos=all_videos,
    )
    out_file.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps(report['summary'], indent=2, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
