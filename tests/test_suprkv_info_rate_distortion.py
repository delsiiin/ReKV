"""Unit and mathematical invariant tests for dual-level Information-Bottleneck Rate-Distortion SuPr-KV."""
from argparse import Namespace
import math
import unittest

import torch

from model.suprkv.cache import (
    LayerFrame, StreamingKVCache, _combine_fisher_r8_tensor,
    _unpacked_grouped_spans, _DEFAULT_R8,
)
from model.suprkv.runtime import StreamingConfig
from model.suprkv.segments import (
    frame_local_query_scores,
    frame_query_stats,
    frame_info_nucleus_scores,
    compute_info_nucleus_mask,
)
from video_qa.methods.suprkv import SuPrKVMethod


class InfoRateDistortionTests(unittest.TestCase):
    def test_majority_bias_paradox_and_perturbation_bound(self):
        """Verify Proposition 1 (frame_mean_query drops rare foreground) and Theorem 1 (frame_info_nucleus reverses it + exact error bound)."""
        torch.manual_seed(0)
        kv_heads, q_heads, tokens, dim = 2, 4, 100, 32
        bg_n = 85

        # Orthogonal cluster directions: 85% background (e0), 15% rare foreground (e1).
        q = torch.zeros((q_heads, tokens, dim), dtype=torch.float32)
        k = torch.zeros((kv_heads, tokens, dim), dtype=torch.float32)
        v = torch.zeros((kv_heads, tokens, dim), dtype=torch.float32)

        q[:, :bg_n, 0] = 2.0
        k[:, :bg_n, 0] = 2.0
        v[:, :bg_n, 0] = 1.0

        q[:, bg_n:, 1] = 2.0
        k[:, bg_n:, 1] = 2.0
        v[:, bg_n:, 1] = 3.0

        entry = LayerFrame.full(k, v, dtype=torch.float32)

        # Baseline frame_mean_query: keeps 100% redundant background, prunes 100% rare foreground.
        q_mean = q.mean(dim=1, keepdim=False).unsqueeze(0)
        legacy_scores = frame_local_query_scores(q_mean, [k], headwise=True)[0]
        legacy_part = entry.classify_scores(legacy_scores)
        legacy_kept_h0 = set(legacy_part.high_indices[:legacy_part.high_offsets[1]].tolist())
        self.assertTrue(all(idx < bg_n for idx in legacy_kept_h0))
        self.assertEqual(len(legacy_kept_h0.intersection(range(bg_n, tokens))), 0)

        # Stage 1 zero-parameter frame_info_nucleus: retains 100% of rare foreground AND drops 100% redundant background.
        q_stats = frame_query_stats(q).unsqueeze(0)
        psi = frame_info_nucleus_scores(q_stats, [k], [v], headwise=True, frame_local=True)
        info_part = entry.classify_info_scores(psi[0])
        info_kept_h0 = set(info_part.high_indices[:info_part.high_offsets[1]].tolist())
        self.assertEqual(info_kept_h0, set(range(bg_n, tokens)))

        # Verify Scheffe variational optimality + Value shift/scale invariance + Theorem 1 deterministic error bound.
        qr = torch.randn((q_heads, tokens, dim), dtype=torch.float32)
        kr = torch.randn((kv_heads, tokens, dim), dtype=torch.float32)
        vr = torch.randn((kv_heads, tokens, dim), dtype=torch.float32)
        qs_r = frame_query_stats(qr).unsqueeze(0)
        psi_r = frame_info_nucleus_scores(qs_r, [kr], [vr], headwise=True, frame_local=True)
        mask_r = compute_info_nucleus_mask(psi_r[0])

        # Value shift + scale invariance (e.g. Qwen2 v_proj.bias).
        v_bias = torch.linspace(-50.0, 50.0, dim, dtype=torch.float32).view(1, 1, dim)
        psi_shift = frame_info_nucleus_scores(qs_r, [kr], [3.7 * vr + v_bias], headwise=True, frame_local=True)
        mask_shift = compute_info_nucleus_mask(psi_shift[0])
        self.assertTrue(torch.equal(mask_r, mask_shift))

        # Scheffe theorem: mask_r uniquely maximizes p(S) - |S|/N = D_TV(p, u).
        p0 = psi_r[0, 0] / psi_r[0, 0].sum()
        keep0 = mask_r[0]
        net_gain = p0[keep0].sum().item() - keep0.float().mean().item()
        tv_dist = 0.5 * (p0 - (1.0 / tokens)).abs().sum().item()
        self.assertAlmostEqual(net_gain, tv_dist, places=5)

        qm_h0 = qs_r[0, 0, :2].mean(0)
        qv_h0 = qs_r[0, 1, :2].mean(0) + (qs_r[0, 0, :2] - qm_h0.unsqueeze(0)).square().mean(0)
        dk0 = kr[0] - kr[0].mean(0, keepdim=True)
        m0 = (dk0 @ qm_h0) / math.sqrt(dim)
        s_sq0 = ((dk0 * dk0) @ qv_h0 / float(dim)).clamp(min=0.0)
        temp_sq0 = 1.0 + (m0.square() + s_sq0).mean()
        logits0 = m0 * torch.rsqrt(temp_sq0) + 0.5 * torch.log1p(s_sq0 / temp_sq0)
        pi0 = torch.softmax(logits0, dim=-1)
        y_full = (pi0.unsqueeze(-1) * vr[0]).sum(0)
        pi_keep_sum = pi0[keep0].sum().item()
        y_hat = (pi0[keep0].unsqueeze(-1) * vr[0][keep0]).sum(0) / pi_keep_sum
        actual_err = (y_full - y_hat).norm().item()
        dropped_psi = psi_r[0, 0][~keep0].sum().item()
        dropped_pi = pi0[~keep0].sum().item()
        bound = dropped_psi / max(1.0 - dropped_pi, 1e-12)
        self.assertLessEqual(actual_err, bound + 1e-5)

    def test_blank_frame_shrinks_to_single_representative_token(self):
        """Verify blank/constant value frames shrink to 1 canonical token with zero hyperparameters."""
        kv_heads, q_heads, tokens, dim = 2, 4, 196, 32
        q = torch.randn((q_heads, tokens, dim), dtype=torch.float32)
        k = torch.randn((kv_heads, tokens, dim), dtype=torch.float32)
        v = torch.ones((kv_heads, tokens, dim), dtype=torch.float32) * 2.5
        entry = LayerFrame.full(k, v, dtype=torch.float32)
        qs = frame_query_stats(q).unsqueeze(0)
        psi = frame_info_nucleus_scores(qs, [k], [v], headwise=True, frame_local=True)
        part_auto = entry.classify_info_scores(psi[0])
        for h in range(kv_heads):
            self.assertEqual(part_auto.high_offsets[h + 1] - part_auto.high_offsets[h], 1)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA Triton kernels required')
    def test_cuda_triton_stage1_and_stage2_parity(self):
        """Verify Triton fused kernels match PyTorch FP32 reference for Stage 1 and Stage 2."""
        from model.suprkv.scoring_kernels import (
            frame_query_stats as triton_q_stats,
            score_and_partition_frame_info_local,
        )
        from model.suprkv.batch_kernels import compute_r8_ib_unpacked_many
        from model.suprkv.encoding_attention import attend as triton_enc_attend, EncodingSegments

        torch.manual_seed(42)
        device = torch.device('cuda:0')
        kv_heads, q_heads, tokens, dim = 4, 28, 196, 128

        # 1. Query stats parity under large Qwen2-like DC channel bias (1000.0).
        bias = torch.linspace(-1000.0, 1000.0, dim, device=device, dtype=torch.float32).view(1, 1, dim)
        q = (torch.randn((q_heads, tokens, dim), device=device, dtype=torch.float32) * 1.5 + bias).to(torch.float16)
        st_triton = triton_q_stats(q)
        qf = q.float()
        ref_mean = qf.mean(dim=1)
        ref_var = ((qf - ref_mean.unsqueeze(1)).square().mean(dim=1)).clamp(min=0.0)
        torch.testing.assert_close(st_triton[0], ref_mean, atol=1e-2, rtol=1e-3)
        torch.testing.assert_close(st_triton[1], ref_var, atol=2e-2, rtol=2e-3)

        # 2. Fused Stage 1 score + partition parity against Python classify_info_scores.
        k = torch.randn((kv_heads, tokens, dim), device=device, dtype=torch.float16)
        v = torch.randn((kv_heads, tokens, dim), device=device, dtype=torch.float16)
        entry = LayerFrame.full(k, v, dtype=torch.float16)
        fused_out = score_and_partition_frame_info_local([st_triton], [k], [entry], num_frames=1)[0]
        psi_ref = frame_info_nucleus_scores(st_triton.unsqueeze(0), [k], [v], headwise=True, frame_local=True)
        py_part = entry.classify_info_scores(psi_ref[0])
        self.assertEqual(fused_out['high_offsets'], py_part.high_offsets)
        self.assertTrue(torch.equal(fused_out['high_indices'], py_part.high_indices))
        self.assertTrue(torch.equal(fused_out['high_k'], py_part.high_k))
        self.assertTrue(torch.equal(fused_out['high_v'], py_part.high_v))

        # 3. Stage 2 online prefix surprise parity (non-multiple-of-BN historical lengths).
        past_lens = [37, 145, 91, 210]
        heads_seg = []
        for plen in past_lens:
            pk = torch.randn((1, plen, dim), device=device, dtype=torch.float16)
            pv = torch.randn((1, plen, dim), device=device, dtype=torch.float16)
            heads_seg.append(EncodingSegments(((pk, pv),)))
        q_enc = torch.randn((1, q_heads, tokens, dim), device=device, dtype=torch.float16)
        k_enc = torch.randn((1, kv_heads, tokens, dim), device=device, dtype=torch.float16)
        v_enc = torch.randn((1, kv_heads, tokens, dim), device=device, dtype=torch.float16)
        surprise_triton = torch.zeros((kv_heads,), device=device, dtype=torch.float32)
        with torch.inference_mode():
            out_s = triton_enc_attend(q_enc, k_enc, v_enc, heads_seg, surprise_out=surprise_triton)
            out_no_s = triton_enc_attend(q_enc, k_enc, v_enc, heads_seg)
        torch.testing.assert_close(out_s, out_no_s, atol=1e-3, rtol=1e-3)

        grp = q_heads // kv_heads
        causal = torch.triu(torch.ones((tokens, tokens), dtype=torch.bool, device=device), diagonal=1)
        for h_idx, seg in enumerate(heads_seg):
            pk = seg.parts[0][0][0].float()
            qf_h = q_enc[0, h_idx * grp:(h_idx + 1) * grp].float()
            kf_h = k_enc[0, h_idx].float()
            l_hist = torch.einsum('gmd,nd->gmn', qf_h, pk) / math.sqrt(dim)
            l_self = (torch.einsum('gmd,nd->gmn', qf_h, kf_h) / math.sqrt(dim)).masked_fill(causal, float('-inf'))
            lse_h = torch.logsumexp(l_hist, dim=-1)
            lse_t = torch.logaddexp(lse_h, torch.logsumexp(l_self, dim=-1))
            delta = (lse_t - lse_h).clamp(min=0.0)
            ratio = float(past_lens[h_idx]) / torch.arange(1, tokens + 1, device=device, dtype=torch.float32).view(1, -1)
            s_ref = torch.log1p(ratio * (torch.exp(delta) - 1.0)).mean()
            torch.testing.assert_close(surprise_triton[h_idx], s_ref, atol=2e-2, rtol=2e-2)

        # 4. Stage 2 Fisher-weighted r8 + value stats parity.
        hk_u = fused_out['high_k']
        hv_u = fused_out['high_v']
        offs = fused_out['high_offsets']
        q_nsq = torch.tensor([32.0, 256.0, 1024.0, 8.0], device=device, dtype=torch.float32)
        r8_out = torch.zeros((kv_heads,), device=device, dtype=torch.float32)
        descs = [
            (
                hk_u.data_ptr() + offs[h] * dim * hk_u.element_size(),
                hv_u.data_ptr() + offs[h] * dim * hv_u.element_size(),
                offs[h + 1] - offs[h],
                h,
            )
            for h in range(kv_heads)
        ]
        v_var_t, v_mean_t = compute_r8_ib_unpacked_many(descs, q_nsq, r8_out, dim, hk_u.dtype, _DEFAULT_R8, 128)
        for h in range(kv_heads):
            sl_k = hk_u[offs[h]:offs[h + 1]].float()
            sl_v = hv_u[offs[h]:offs[h + 1]].float()
            torch.testing.assert_close(v_mean_t[h], sl_v.mean(dim=0), atol=1e-3, rtol=1e-3)
            torch.testing.assert_close(v_var_t[h], (sl_v - sl_v.mean(dim=0, keepdim=True)).square().mean(), atol=1e-3, rtol=1e-3)
            ks_w, vs_w = _unpacked_grouped_spans(
                hk_u[offs[h]:offs[h + 1]], hv_u[offs[h]:offs[h + 1]], 128, is_compact=True, sqrt_weight=True,
            )
            d8k = 257.0 * torch.sqrt(ks_w.square().sum() / sl_k.numel())
            d8v = 257.0 * torch.sqrt(vs_w.square().sum() / sl_v.numel())
            sig_k = torch.sqrt((sl_k - sl_k.mean(0, keepdim=True)).square().mean())
            sig_v = torch.sqrt((sl_v - sl_v.mean(-1, keepdim=True)).square().mean())
            r8_ref = _combine_fisher_r8_tensor(d8k, sig_k, d8v, sig_v, q_nsq[h], dim)
            torch.testing.assert_close(r8_out[h], r8_ref, atol=1e-4, rtol=1e-3)

    def test_stage2_cross_head_differentiation_convex_hull_and_accounting(self):
        """Verify dead sink heads degrade before active visual heads, outlier heads trigger convex-hull skip, and ledger audits pass."""
        torch.manual_seed(7)
        device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        num_layers, kv_heads, q_heads, tokens, dim = 2, 4, 8, 196, 128
        sink = tuple(
            (
                torch.randn((kv_heads, 8, dim), device=device, dtype=torch.float16),
                torch.randn((kv_heads, 8, dim), device=device, dtype=torch.float16),
            )
            for _ in range(num_layers)
        )
        cache = StreamingKVCache(
            sink, budget_tokens=480, frame_tokens=tokens, recent_frames=2, group_size=128,
            dtype=torch.float16, compression_granularity='head', scoring_scope='frame',
            rate_policy='info_bottleneck',
        )

        for fid in range(22):
            layers = []
            s_keys = []
            f_queries = []
            p_surps = []
            for _ in range(num_layers):
                k = torch.randn((kv_heads, tokens, dim), device=device, dtype=torch.float16)
                v = torch.randn((kv_heads, tokens, dim), device=device, dtype=torch.float16)
                # Head 0: dead sink head (tiny surprise & low V energy -> degraded/evicted first).
                v[0].mul_(0.05)
                k[0].mul_(0.05)
                # Head 1: massive-activation channel outlier across kept tokens (r8 ~ 0.017 -> r2 > 1 -> 4->0 convex-hull skip!).
                k[1].mul_(0.05)
                k[1, 0, :] = 20.0
                k[1, 1, :] = -20.0
                v[1].mul_(0.05)
                v[1, :, 0] = 20.0
                v[1, :, 1] = -20.0
                # Head 3: rich semantic visual head (high surprise, high well-conditioned Gaussian V energy).
                v[3].mul_(3.0)
                q = torch.randn((q_heads, tokens, dim), device=device, dtype=torch.float16) * 2.0
                layers.append((k, v))
                s_keys.append(k.clone())
                f_queries.append(frame_query_stats(q))
                p_surps.append(torch.tensor([0.01, 0.35, 0.70, 2.20], device=device, dtype=torch.float32))
            cache.append_and_close_frame(
                float(fid), layers, score_keys=s_keys, frame_queries=f_queries,
                scoring_strategy='frame_info_nucleus', prefix_surprises=p_surps,
                rope_start=8 + fid * tokens,
            )
            self.assertLessEqual(cache.persistent_bytes(), cache.budget)

        cache.audit_accounting()
        diag = cache.rate_table_diagnostics()
        self.assertIsNotNone(diag)
        self.assertEqual(diag['config']['rate_policy'], 'info_bottleneck')
        self.assertGreater(diag['hull_skips'], 0)

        recent = set(cache.recent_ids)
        h0_bits, h3_bits = [], []
        for fid, frame in cache.frames.items():
            if fid in recent:
                continue
            for entry in frame.layers:
                hb = entry.head_bit_widths()
                h0_bits.append(hb[0])
                h3_bits.append(hb[3])
        self.assertGreater(sum(h3_bits), sum(h0_bits))

    def test_config_and_method_result_dir_isolation(self):
        cfg = StreamingConfig()
        self.assertEqual(cfg.scoring_strategy, 'frame_info_nucleus')
        self.assertEqual(cfg.scoring_scope, 'frame')
        self.assertEqual(cfg.compression_granularity, 'head')
        self.assertEqual(cfg.rate_policy, 'info_bottleneck')
        self.assertEqual(cfg.qa_decay, 0.9)

        method = SuPrKVMethod()
        base_args = Namespace(
            model='llava_ov_7b', sample_fps=0.5, retrieve_size=64, budget_tokens=4096,
            qa_budget_tokens=4096, compression_granularity='head', scoring_strategy='frame_mean_query',
            scoring_scope='frame', frame_score_batch_size=1, rate_policy='legacy',
        )
        s1_args = Namespace(**{**vars(base_args), 'scoring_strategy': 'frame_info_nucleus'})
        s2_args = Namespace(**{**vars(base_args), 'rate_policy': 'info_bottleneck'})
        full_args = Namespace(**{**vars(base_args), 'scoring_strategy': 'frame_info_nucleus', 'rate_policy': 'info_bottleneck'})
        default_args = Namespace(
            model='llava_ov_7b', sample_fps=0.5, retrieve_size=64, budget_tokens=4096,
            qa_budget_tokens=4096,
        )

        dirs = {
            method.result_dir(base_args, 'egoschema'),
            method.result_dir(s1_args, 'egoschema'),
            method.result_dir(s2_args, 'egoschema'),
            method.result_dir(full_args, 'egoschema'),
        }
        self.assertEqual(len(dirs), 4)
        self.assertEqual(method.result_dir(default_args, 'egoschema'), method.result_dir(full_args, 'egoschema'))
        self.assertTrue(method.result_dir(base_args, 'egoschema').endswith(
            'budget_4096/qa_budget_4096/compression_head/scoring_frame_mean_query/per_frame/batch_1'
        ))

    def test_dimensional_alignment_and_scale_invariance(self):
        """Verify cross-head/cross-layer scale invariance, temporal Value response, and exact slot-byte convex hull."""
        torch.manual_seed(123)
        device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        kv_heads, q_heads, tokens, dim = 2, 4, 196, 128

        # 1. Stage-1 layer-shared (`headwise=False`) invariance to arbitrary per-head Value scales & biases.
        q = torch.randn((q_heads, tokens, dim), device=device, dtype=torch.float32)
        k = torch.randn((kv_heads, tokens, dim), device=device, dtype=torch.float32)
        v = torch.randn((kv_heads, tokens, dim), device=device, dtype=torch.float32)
        qs = frame_query_stats(q).unsqueeze(0)
        psi_layer_base = frame_info_nucleus_scores(qs, [k], [v], headwise=False, frame_local=True)
        v_rescaled = v.clone()
        v_rescaled[0] = v[0] * 500.0 + 30.0
        v_rescaled[1] = v[1] * 0.002 - 45.0
        psi_layer_scaled = frame_info_nucleus_scores(qs, [k], [v_rescaled], headwise=False, frame_local=True)
        torch.testing.assert_close(psi_layer_base, psi_layer_scaled, atol=1e-5, rtol=1e-4)
        self.assertTrue(torch.equal(compute_info_nucleus_mask(psi_layer_base),
                                    compute_info_nucleus_mask(psi_layer_scaled)))

        # 2. Stage-2 cross-layer Value scale invariance, temporal innovation sensitivity, and offline surprise baseline.
        sink = (
            (torch.zeros((kv_heads, 4, dim), device=device, dtype=torch.float16),
             torch.zeros((kv_heads, 4, dim), device=device, dtype=torch.float16)),
            (torch.zeros((kv_heads, 4, dim), device=device, dtype=torch.float16),
             torch.zeros((kv_heads, 4, dim), device=device, dtype=torch.float16)),
        )
        cache = StreamingKVCache(
            sink, budget_tokens=100000, frame_tokens=tokens, recent_frames=1, group_size=128,
            dtype=torch.float16, compression_granularity='head', scoring_scope='frame',
            rate_policy='info_bottleneck',
        )
        base_v = torch.randn((kv_heads, tokens, dim), device=device, dtype=torch.float32)
        base_k = torch.randn((kv_heads, tokens, dim), device=device, dtype=torch.float16)
        base_qs = frame_query_stats(q.to(torch.float16))
        # Append 4 identical quiet frames (amplitude ~ 0.1), 1 global high-energy scene cut (amplitude ~ 1.5),
        # and 1 dark low-energy frame (amplitude ~ 0.02); Layer 1 is scaled 100x larger than Layer 0.
        amplitudes = [0.1, 0.1, 0.1, 0.1, 1.5, 0.02]
        for fid, amp in enumerate(amplitudes):
            v0 = (base_v * amp).to(torch.float16)
            v1 = ((base_v * amp) * 100.0).to(torch.float16)
            # Omit prefix_surprises to also verify offline mem_nov fallback zero-novelty baseline = ln(2).
            cache.append_and_close_frame(
                float(fid), [(base_k.clone(), v0), (base_k.clone(), v1)],
                score_keys=[base_k.clone(), base_k.clone()],
                frame_queries=[base_qs, base_qs],
                scoring_strategy='frame_info_nucleus', prefix_surprises=None,
                rope_start=4 + fid * tokens,
            )
        table = cache._head_table
        cands = sorted(cache.frames)
        table.sync_novelty(cache.frames)
        table.sync_r8(cache.frames, cands, cache.group_size)
        table.sync_meta(cache.frames, cands, cache.group_size)

        # Duplicate frame 1 (mem_nov == 0) must calibrate to ln(2) nats (1.0 bit), matching frame 0.
        row0, row1 = table.fid_to_row[0], table.fid_to_row[1]
        torch.testing.assert_close(table.prefix_surprise[row1], table.prefix_surprise[row0], atol=1e-4, rtol=1e-4)

        # Cross-layer 100x Value scale invariance + cross-frame temporal sensitivity.
        for fid in cands:
            r = table.fid_to_row[fid]
            torch.testing.assert_close(table.val_energy[r, 0], table.val_energy[r, 1], atol=2e-2, rtol=2e-2)
        r_cut = table.fid_to_row[4]
        r_dark = table.fid_to_row[5]
        self.assertGreater(float(table.val_energy[r_cut, 0].mean()), 2.0)
        self.assertLess(float(table.val_energy[r_dark, 0].mean()), 0.2)

        # 3. Stage-1 1-token concentrated anchor head vs bloated multi-token head in Stage-2 byte convex hull:
        # 1-token anchor must reject memory-inflating 16->8/4/2 packings and carry much higher cost/byte.
        v_anchor = torch.ones((kv_heads, tokens, dim), device=device, dtype=torch.float16) * 0.5
        cache.append_and_close_frame(
            6.0, [(base_k.clone(), v_anchor), (base_k.clone(), v_anchor.clone())],
            score_keys=[base_k.clone(), base_k.clone()],
            frame_queries=[base_qs, base_qs],
            scoring_strategy='frame_info_nucleus',
            prefix_surprises=[torch.full((kv_heads,), math.log(2.0), device=device),
                              torch.full((kv_heads,), math.log(2.0), device=device)],
            rope_start=4 + 6 * tokens,
        )
        cands = sorted(cache.frames)
        table.sync_novelty(cache.frames)
        table.sync_r8(cache.frames, cands, cache.group_size)
        table.sync_meta(cache.frames, cands, cache.group_size)
        r_anchor = table.fid_to_row[6]
        r_bloated = table.fid_to_row[0]
        # Equalize importance & r8 to isolate pure slot-byte convex hull geometry (n=1 vs n~98).
        w_eq = torch.ones((2, 1), device=device, dtype=torch.float32)
        r8_eq = torch.full((2, 1), 0.01, device=device, dtype=torch.float32)
        bits_eq = torch.full((2, 1), 16, device=device, dtype=torch.int8)
        sb_pair = torch.stack([table.slot_bytes[r_anchor, 0, :1], table.slot_bytes[r_bloated, 0, :1]], dim=0)
        costs, tbits, hsaved = table._compute_ib_hull_step(bits_eq, r8_eq, w_eq, sb_pair)
        self.assertEqual(int(tbits[0, 0]), 0)  # n=1 skips memory-increasing 8/4/2 packings
        self.assertGreater(int(hsaved[0, 0]), 0)
        self.assertGreater(float(costs[0, 0]), 10.0 * float(costs[1, 0]))  # n=1 anchor protected per byte
        cache.audit_accounting()

    def test_dynamic_frame_tokens_none_and_ib_calibration(self):
        """Verify Qwen2.5-VL dynamic resolution (`frame_tokens=None`) initializes and calibrates `ib_ref_bytes`."""
        kv_heads, q_heads, tokens, dim = 2, 4, 64, 64
        sink = (
            (torch.zeros((kv_heads, 6, dim), dtype=torch.float16),
             torch.zeros((kv_heads, 6, dim), dtype=torch.float16)),
        )
        cache = StreamingKVCache(
            sink, budget_tokens=2048, frame_tokens=None, recent_frames=1, group_size=64,
            dtype=torch.float16, compression_granularity='head', scoring_scope='frame',
            rate_policy='info_bottleneck',
        )
        self.assertEqual(cache._head_table.ib_ref_bytes, float(2 * 196 * dim))
        k = torch.randn((kv_heads, tokens, dim), dtype=torch.float16)
        v = torch.randn((kv_heads, tokens, dim), dtype=torch.float16)
        qs = frame_query_stats(torch.randn((q_heads, tokens, dim), dtype=torch.float16))
        cache.append_and_close_frame(
            0.0, [(k, v)], score_keys=[k.clone()], frame_queries=[qs],
            scoring_strategy='frame_info_nucleus', rope_start=6, grid_hw=(8, 8),
        )
        self.assertEqual(cache._head_table.ib_ref_bytes, float(2 * tokens * dim))
        cache.audit_accounting()

    def test_rate_policy_validation_and_result_dir_invariance(self):
        """Verify invalid IB/scope combos are rejected upfront and unused legacy flags do not split IB result_dir."""
        from types import SimpleNamespace
        from observation.server import validate_params

        with self.assertRaisesRegex(ValueError, 'info_bottleneck'):
            StreamingConfig(compression_granularity='layer', rate_policy='info_bottleneck')
        with self.assertRaisesRegex(ValueError, 'info_bottleneck'):
            StreamingConfig(compression_granularity='head', offload_enabled=True, rate_policy='info_bottleneck')

        sink = ((torch.zeros((2, 4, 32), dtype=torch.float16), torch.zeros((2, 4, 32), dtype=torch.float16)),)
        with self.assertRaisesRegex(ValueError, 'info_bottleneck'):
            StreamingKVCache(sink, budget_tokens=512, frame_tokens=16, compression_granularity='layer',
                             rate_policy='info_bottleneck')
        with self.assertRaisesRegex(ValueError, 'info_bottleneck'):
            StreamingKVCache(sink, budget_tokens=512, frame_tokens=16, compression_granularity='head',
                             offload_enabled=True, rate_policy='info_bottleneck')

        method = SuPrKVMethod()
        valid_ib = Namespace(
            retrieve_size=64, model='llava_ov_7b', sample_fps=0.5, budget_tokens=4096,
            compression_granularity='head', offload_enabled=False,
            scoring_strategy='frame_info_nucleus', scoring_scope='frame',
            rate_policy='info_bottleneck', frame_score_batch_size=1,
            ema_alpha=0.2, qa_decay=0.9, distortion_exponent=1.25, novelty_clamp=4.0, novelty_power=1.0,
        )
        method.validate(valid_ib)
        with self.assertRaisesRegex(ValueError, 'info_bottleneck'):
            method.validate(Namespace(**{**vars(valid_ib), 'compression_granularity': 'layer'}))
        with self.assertRaisesRegex(ValueError, 'info_bottleneck'):
            method.validate(Namespace(**{**vars(valid_ib), 'offload_enabled': True}))
        with self.assertRaisesRegex(ValueError, 'scoring_scope=frame'):
            method.validate(Namespace(**{**vars(valid_ib), 'scoring_strategy': 'summary', 'rate_policy': 'legacy'}))

        # Unused legacy hyperparameters must not create duplicate IB result directories.
        ib_tuned_legacy_flags = Namespace(**{
            **vars(valid_ib),
            'ema_alpha': 0.5,
            'distortion_exponent': 2.0,
            'novelty_clamp': 2.0,
            'novelty_power': 0.0,
        })
        self.assertEqual(method.result_dir(valid_ib, 'egoschema'),
                         method.result_dir(ib_tuned_legacy_flags, 'egoschema'))
        # qa_decay remains active under IB and must still isolate result_dir.
        self.assertNotEqual(method.result_dir(valid_ib, 'egoschema'),
                            method.result_dir(Namespace(**{**vars(valid_ib), 'qa_decay': 0.5}), 'egoschema'))

        # Observation server normalizes inactive IB selections back to legacy (matching UI fallback).
        dataset = SimpleNamespace(get=lambda _: dict(conversations=[dict(question='q')]))
        base = dict(sample_id='s', mode='compression', rate_policy='info_bottleneck')
        self.assertEqual(validate_params(dict(base, compression_granularity='layer'), dataset)['rate_policy'], 'legacy')
        self.assertEqual(
            validate_params(dict(base, compression_granularity='head', offload_enabled=True), dataset)['rate_policy'],
            'legacy',
        )
        self.assertEqual(
            validate_params(dict(base, compression_granularity='head', offload_enabled=False), dataset)['rate_policy'],
            'info_bottleneck',
        )

    def test_info_bottleneck_uses_selective_hits_in_qa_posterior(self):
        """Verify selective retrieval hits protect slots in IB importance even when qa_prob is zero."""
        sink = ((torch.zeros((2, 4, 32), dtype=torch.float16), torch.zeros((2, 4, 32), dtype=torch.float16)),)
        cache = StreamingKVCache(
            sink, budget_tokens=4096, frame_tokens=16, recent_frames=1, group_size=16,
            dtype=torch.float16, compression_granularity='head', scoring_scope='frame',
            rate_policy='info_bottleneck',
        )
        k = torch.randn((2, 16, 32), dtype=torch.float16)
        v = torch.randn((2, 16, 32), dtype=torch.float16)
        qs = frame_query_stats(torch.randn((4, 16, 32), dtype=torch.float16))
        for fid in range(2):
            cache.append_and_close_frame(
                float(fid), [(k.clone(), v.clone())], score_keys=[k.clone()], frame_queries=[qs],
                scoring_strategy='frame_info_nucleus', rope_start=4 + fid * 16,
            )
        table = cache._head_table
        table.sync_novelty(cache.frames)
        table.sync_r8(cache.frames, [0, 1], 16)
        table.sync_meta(cache.frames, [0, 1], 16)
        before = table.begin_event([0], cache.next_id, cache.recent_frames)
        row0 = table.fid_to_row[0]
        table.hits[row0, 0, 0] = 2.0
        after = table.begin_event([0], cache.next_id, cache.recent_frames)
        self.assertAlmostEqual(
            float(after['importance'][0, 0, 0]) / float(before['importance'][0, 0, 0]),
            3.0,
            places=5,
        )
        self.assertAlmostEqual(
            float(after['importance'][0, 0, 1]),
            float(before['importance'][0, 0, 1]),
            places=6,
        )

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required for batched encoding prefix surprise path')
    def test_encoding_prefix_uses_batched_surprise_from_frame_zero(self):
        """Verify fid=0 and unpartitioned batch_size>1 frames use HeadwiseRotaryCache + encoding_plan for IB surprise."""
        from model.suprkv.attention import EncodingKV
        from model.suprkv.encoding import EncodingPrefix
        from model.suprkv.packed_attention import HeadwiseRotaryCache

        device = torch.device('cuda:0')
        sink = ((torch.randn((2, 8, 64), device=device, dtype=torch.float16),
                 torch.randn((2, 8, 64), device=device, dtype=torch.float16)),)
        cache = StreamingKVCache(
            sink, budget_tokens=4096, frame_tokens=32, recent_frames=1, group_size=32,
            dtype=torch.float16, compression_granularity='head', scoring_scope='frame',
            rate_policy='info_bottleneck',
        )
        prefix = EncodingPrefix()

        # Without prefix surprise, fid=0 keeps EncodingKV.
        ctxs_no_surp = prefix.contexts(cache, capture_scores=True, capture_frame_query=False,
                                       capture_query_stats=True, capture_prefix_surprise=False)
        self.assertIsInstance(ctxs_no_surp[0].past, EncodingKV)

        # With prefix surprise, fid=0 immediately uses batched HeadwiseRotaryCache + CachedLayerEncodingPlan.
        ctxs_f0 = prefix.contexts(cache, capture_scores=True, capture_frame_query=False,
                                  capture_query_stats=True, capture_prefix_surprise=True)
        self.assertIsInstance(ctxs_f0[0].past, HeadwiseRotaryCache)
        self.assertIsNotNone(ctxs_f0[0].past.encoding_plan)

        # With an unpartitioned open frame (batch_size > 1), fid=1 also uses the batched Triton plan.
        k0 = torch.randn((2, 32, 64), device=device, dtype=torch.float16)
        v0 = torch.randn((2, 32, 64), device=device, dtype=torch.float16)
        cache.append_frame(0.0, [(k0, v0)], score_keys=[k0.clone()], rope_start=8)
        ctxs_f1 = prefix.contexts(cache, capture_scores=True, capture_frame_query=False,
                                  capture_query_stats=True, capture_prefix_surprise=True)
        self.assertIsInstance(ctxs_f1[0].past, HeadwiseRotaryCache)
        self.assertIsNotNone(ctxs_f1[0].past.encoding_plan)
        self.assertEqual(ctxs_f1[0].past.encoding_plan.total_tokens, 2 * (8 + 32 + 32))

    def test_stage2_val_energy_o_proj_gauge_invariance_and_functional_scaling(self):
        """Verify Stage-2 val_energy is invariant to per-KV-head (v_h -> alpha_h v_h, W_O^(h) -> alpha_h^-1 W_O^(h))."""
        from types import SimpleNamespace
        from model.suprkv.onevision import extract_o_proj_head_norms

        torch.manual_seed(99)
        device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        num_layers, kv_heads, q_heads, tokens, dim, hidden = 2, 4, 8, 64, 32, 128
        group = q_heads // kv_heads

        # Build two functionally identical decoders: decoder_gauge rescales each (l, h) by alpha and o_proj by 1/alpha.
        alphas = torch.tensor(
            [[10.0, 0.1, 3.5, 0.25], [0.2, 5.0, 1.0, 8.0]],
            dtype=torch.float32, device=device,
        )
        base_weights = [torch.randn((hidden, q_heads * dim), device=device, dtype=torch.float32) for _ in range(num_layers)]
        gauge_weights = []
        for l_idx, w in enumerate(base_weights):
            w_g = w.view(hidden, kv_heads, group, dim).clone()
            for h_idx in range(kv_heads):
                w_g[:, h_idx] = w_g[:, h_idx] / alphas[l_idx, h_idx]
            gauge_weights.append(w_g.reshape(hidden, q_heads * dim))

        def make_decoder(weights):
            cfg = SimpleNamespace(num_attention_heads=q_heads, num_key_value_heads=kv_heads)
            return SimpleNamespace(layers=[
                SimpleNamespace(self_attn=SimpleNamespace(
                    config=cfg, head_dim=dim, o_proj=SimpleNamespace(weight=w),
                ))
                for w in weights
            ])

        norms_base = extract_o_proj_head_norms(make_decoder(base_weights))
        norms_gauge = extract_o_proj_head_norms(make_decoder(gauge_weights))
        self.assertIsNotNone(norms_base)
        self.assertIsNotNone(norms_gauge)
        torch.testing.assert_close(norms_gauge * alphas, norms_base, atol=1e-5, rtol=1e-5)

        sink = tuple(
            (torch.zeros((kv_heads, 4, dim), device=device, dtype=torch.float16),
             torch.zeros((kv_heads, 4, dim), device=device, dtype=torch.float16))
            for _ in range(num_layers)
        )
        cache_base = StreamingKVCache(
            sink, budget_tokens=100000, frame_tokens=tokens, recent_frames=1, group_size=64,
            dtype=torch.float16, compression_granularity='head', scoring_scope='frame',
            rate_policy='info_bottleneck', o_proj_norms=norms_base,
        )
        cache_gauge = StreamingKVCache(
            sink, budget_tokens=100000, frame_tokens=tokens, recent_frames=1, group_size=64,
            dtype=torch.float16, compression_granularity='head', scoring_scope='frame',
            rate_policy='info_bottleneck', o_proj_norms=norms_gauge,
        )

        qs = [frame_query_stats(torch.randn((q_heads, tokens, dim), device=device, dtype=torch.float16))
              for _ in range(num_layers)]
        for fid in range(3):
            ks = [torch.randn((kv_heads, tokens, dim), device=device, dtype=torch.float16) for _ in range(num_layers)]
            vs_base = [torch.randn((kv_heads, tokens, dim), device=device, dtype=torch.float32) * (1.0 + 0.5 * fid)
                       for _ in range(num_layers)]
            vs_gauge = [
                (vs_base[l] * alphas[l].view(kv_heads, 1, 1)).to(torch.float16)
                for l in range(num_layers)
            ]
            cache_base.append_and_close_frame(
                float(fid), [(ks[l], vs_base[l].to(torch.float16)) for l in range(num_layers)],
                score_keys=[k.clone() for k in ks], frame_queries=qs,
                scoring_strategy='frame_info_nucleus', rope_start=4 + fid * tokens,
            )
            cache_gauge.append_and_close_frame(
                float(fid), [(ks[l], vs_gauge[l]) for l in range(num_layers)],
                score_keys=[k.clone() for k in ks], frame_queries=qs,
                scoring_strategy='frame_info_nucleus', rope_start=4 + fid * tokens,
            )

        for cache in (cache_base, cache_gauge):
            cache._head_table.sync_r8(cache.frames, [0, 1, 2], cache.group_size)
        for fid in (0, 1, 2):
            rb = cache_base._head_table.fid_to_row[fid]
            rg = cache_gauge._head_table.fid_to_row[fid]
            torch.testing.assert_close(
                cache_base._head_table.val_energy[rb],
                cache_gauge._head_table.val_energy[rg],
                atol=2e-2, rtol=2e-2,
            )

        # Functional scaling: with identical Q/K/V across heads, a head with 3x larger ||W_O^(h)|| gets 3x higher val_energy.
        eq_v = torch.randn((1, tokens, dim), device=device, dtype=torch.float16).expand(kv_heads, -1, -1).contiguous()
        eq_k = torch.randn((1, tokens, dim), device=device, dtype=torch.float16).expand(kv_heads, -1, -1).contiguous()
        eq_q = torch.randn((group, tokens, dim), device=device, dtype=torch.float16).repeat(kv_heads, 1, 1).contiguous()
        eq_qs = [frame_query_stats(eq_q) for _ in range(num_layers)]
        custom_norms = torch.tensor([[3.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0]], device=device, dtype=torch.float32)
        cache_func = StreamingKVCache(
            sink, budget_tokens=100000, frame_tokens=tokens, recent_frames=1, group_size=64,
            dtype=torch.float16, compression_granularity='head', scoring_scope='frame',
            rate_policy='info_bottleneck', o_proj_norms=custom_norms,
        )
        cache_func.append_and_close_frame(
            0.0, [(eq_k.clone(), eq_v.clone()), (eq_k.clone(), eq_v.clone())],
            score_keys=[eq_k.clone(), eq_k.clone()], frame_queries=eq_qs,
            scoring_strategy='frame_info_nucleus', rope_start=4,
        )
        cache_func._head_table.sync_r8(cache_func.frames, [0], cache_func.group_size)
        r0 = cache_func._head_table.fid_to_row[0]
        veng_l0 = cache_func._head_table.val_energy[r0, 0]
        self.assertAlmostEqual(float(veng_l0[0] / veng_l0[1]), 3.0, places=5)
        cache_func.audit_accounting()

    def test_prefix_surprise_sink_decoupled_pytorch_and_triton_parity(self):
        """Verify 3-way sink-decoupled prefix surprise (p_vis * S_vid) parity, fid=0 stability, and dead-sink separation."""
        import math
        from model.suprkv.attention import EncodeLayer, EncodingKV, streaming_attention_forward
        from model.suprkv.encoding import EncodingPrefix
        from model.suprkv.encoding_attention import attend as triton_enc_attend

        ln2 = math.log(2.0)

        def ref_sink_decoupled_surprise(q, k_cur, k_past_list, sink_tokens):
            kv_h = k_cur.shape[1]
            q_h = q.shape[1]
            grp = q_h // kv_h
            cur_len = k_cur.shape[2]
            scale = 1.0 / math.sqrt(q.shape[-1])
            causal = torch.triu(torch.ones((cur_len, cur_len), dtype=torch.bool, device=q.device), diagonal=1)
            t_idx = torch.arange(1, cur_len + 1, dtype=torch.float32, device=q.device).view(1, cur_len)
            out = []
            for h in range(kv_h):
                qh = q[0, h * grp:(h + 1) * grp].float()
                kc = k_cur[0, h].float()
                kp = k_past_list[h][0, 0].float()
                past_len = kp.shape[0]
                sink_eff = min(max(int(sink_tokens), 0), past_len)
                n_vid = past_len - sink_eff
                ls = torch.einsum('gmd,nd->gmn', qh, kc) * scale
                ls = ls.masked_fill(causal, float('-inf'))
                lse_self = torch.logsumexp(ls, dim=-1)
                if n_vid > 0:
                    lv = torch.einsum('gmd,nd->gmn', qh, kp[sink_eff:]) * scale
                    lse_vid = torch.logsumexp(lv, dim=-1)
                    lse_vis = torch.logaddexp(lse_vid, lse_self)
                    s_vid = torch.nn.functional.softplus((lse_self - lse_vid) + torch.log(float(n_vid) / t_idx))
                else:
                    lse_vis = lse_self
                    s_vid = torch.full_like(lse_self, ln2)
                if sink_eff > 0:
                    lk = torch.einsum('gmd,nd->gmn', qh, kp[:sink_eff]) * scale
                    lse_sink = torch.logsumexp(lk, dim=-1)
                    p_vis = torch.sigmoid(lse_vis - lse_sink)
                else:
                    p_vis = torch.ones_like(lse_vis)
                out.append(float((p_vis * s_vid).mean().item()))
            return torch.tensor(out, dtype=torch.float32, device=q.device)

        # 1. CPU PyTorch fallback via streaming_attention_forward (EncodingKV + sink_tokens=14).
        torch.manual_seed(101)
        sink_len, cur_len, dim = 14, 48, 32
        kv_heads, q_heads = 2, 4
        # Build identity RoPE bias (cos=1, sin=0) so q/k remain unchanged after rotate_at.
        class _IdentityRoPE:
            def __init__(self, d):
                self.inv_freq = torch.zeros(d // 2, dtype=torch.float32)
                self.distance_scale = 1.0

        q_in = torch.randn((1, cur_len, q_heads * dim), dtype=torch.float32)
        k_in = torch.randn((1, cur_len, kv_heads * dim), dtype=torch.float32)
        v_in = torch.randn((1, cur_len, kv_heads * dim), dtype=torch.float32)
        past_k = torch.randn((1, kv_heads, sink_len, dim), dtype=torch.float32)
        past_v = torch.randn((1, kv_heads, sink_len, dim), dtype=torch.float32)
        # Head 1 is a dead text-sink head: queries and sink keys share a strong positive sink direction.
        sink_dir_cpu = torch.zeros(dim, dtype=torch.float32)
        sink_dir_cpu[0] = 1.0
        q_in_view = q_in.view(1, cur_len, q_heads, dim)
        q_in_view[:, :, 2:, :] = q_in_view[:, :, 2:, :] * 0.25 + sink_dir_cpu * 4.0
        past_k[0, 1] = sink_dir_cpu.view(1, dim).expand(sink_len, dim) * 8.0

        fwd = streaming_attention_forward(n_local=256, n_init=sink_len, fattn=False)
        ctx = EncodeLayer(
            past=EncodingKV(past_k, past_v),
            next_position=sink_len,
            capture_scores=False,
            capture_prefix_surprise=True,
            sink_tokens=sink_len,
        )
        fwd(
            object(), q_in, k_in, _IdentityRoPE(dim), True, ctx,
            lambda x: x, lambda x: k_in, lambda x: v_in, lambda x: x,
            dim, q_heads, kv_heads,
        )
        q_4d = q_in.view(1, cur_len, q_heads, dim).transpose(1, 2).contiguous()
        k_4d = k_in.view(1, cur_len, kv_heads, dim).transpose(1, 2).contiguous()
        expected_cpu = ref_sink_decoupled_surprise(
            q_4d, k_4d, [past_k[:, h:h + 1] for h in range(kv_heads)], sink_len,
        )
        torch.testing.assert_close(ctx.prefix_surprise, expected_cpu, atol=1e-4, rtol=1e-4)
        # Active head at fid=0 stays near E[t/(14+t)]*ln(2) (~0.40 for cur_len=48); dead-sink head is suppressed.
        self.assertGreater(float(ctx.prefix_surprise[0]), 0.35)
        self.assertLess(float(ctx.prefix_surprise[1]), 0.05)

        if not torch.cuda.is_available():
            return

        # 2. CUDA Triton parity for BOTH GQA (_attend_gqa, group=4) and MHA (_attend, group=1).
        device = torch.device('cuda:0')
        dtype = torch.float16
        dim_gpu = 64
        cur_gpu = 96
        past_lens = [14, 37, 145, 210]  # fid=0 (n_vid=0), single-tile mixed, straddling, multi-tile
        for q_h, kv_h in ((16, 4), (4, 4)):
            torch.manual_seed(202 + q_h)
            qg = torch.randn((1, q_h, cur_gpu, dim_gpu), device=device, dtype=dtype) * 0.5
            kg = torch.randn((1, kv_h, cur_gpu, dim_gpu), device=device, dtype=dtype) * 0.5
            vg = torch.randn((1, kv_h, cur_gpu, dim_gpu), device=device, dtype=dtype) * 0.5
            sink_dir_gpu = torch.zeros(dim_gpu, device=device, dtype=dtype)
            sink_dir_gpu[0] = 1.0
            grp = q_h // kv_h
            qg[:, grp:2 * grp] = qg[:, grp:2 * grp] * 0.25 + sink_dir_gpu * 4.0
            heads_kv = []
            for h, plen in enumerate(past_lens):
                pk = torch.randn((1, 1, plen, dim_gpu), device=device, dtype=dtype) * 0.5
                pv = torch.randn((1, 1, plen, dim_gpu), device=device, dtype=dtype) * 0.5
                if h == 1:
                    # Make head 1 strongly sink-dominant (~99% sink mass) inside a mixed tile.
                    pk[0, 0, :sink_len] = sink_dir_gpu.view(1, dim_gpu) * 12.0
                heads_kv.append(EncodingKV(pk, pv))
            surp_buf = torch.empty((kv_h,), device=device, dtype=torch.float32)
            with torch.inference_mode():
                out_no_s = triton_enc_attend(qg, kg, vg, heads_kv)
                out_s = triton_enc_attend(qg, kg, vg, heads_kv, surprise_out=surp_buf, sink_tokens=sink_len)
            torch.testing.assert_close(out_s, out_no_s, atol=1e-2, rtol=1e-2)
            ref_s = ref_sink_decoupled_surprise(qg, kg, [h.key for h in heads_kv], sink_len)
            torch.testing.assert_close(surp_buf, ref_s, atol=3e-3, rtol=3e-3)
            # Head 0 (fid=0, active) stays near E[t/(14+t)]*ln(2) (~0.488 for cur_gpu=96); Head 1 (dead sink) stays tiny.
            self.assertGreater(float(surp_buf[0]), 0.45)
            self.assertLess(float(surp_buf[1]), 0.05)

        # 3. Length invariance under strong text sink: duplicate frame at N_vid=196 vs N_vid=1960.
        torch.manual_seed(303)
        frame_len = 196
        q_dup = torch.randn((1, 8, frame_len, dim_gpu), device=device, dtype=dtype) * 0.5
        k_dup = torch.randn((1, 2, frame_len, dim_gpu), device=device, dtype=dtype) * 0.5
        v_dup = torch.randn((1, 2, frame_len, dim_gpu), device=device, dtype=dtype) * 0.5
        sink_k = torch.randn((1, 2, sink_len, dim_gpu), device=device, dtype=dtype) * 0.5
        sink_v = torch.randn((1, 2, sink_len, dim_gpu), device=device, dtype=dtype) * 0.5
        # Head 1 is a persistent dead sink head across both short and long horizons.
        sink_dir_dup = torch.zeros(dim_gpu, device=device, dtype=dtype)
        sink_dir_dup[0] = 1.0
        q_dup[:, 4:8] = q_dup[:, 4:8] * 0.25 + sink_dir_dup * 4.0
        sink_k[0, 1] = sink_dir_dup.view(1, dim_gpu) * 20.0

        surp_short = torch.empty((2,), device=device, dtype=torch.float32)
        surp_long = torch.empty((2,), device=device, dtype=torch.float32)
        heads_short = [
            EncodingKV(torch.cat([sink_k[:, h:h + 1], k_dup[:, h:h + 1]], dim=2),
                       torch.cat([sink_v[:, h:h + 1], v_dup[:, h:h + 1]], dim=2))
            for h in range(2)
        ]
        heads_long = [
            EncodingKV(torch.cat([sink_k[:, h:h + 1], k_dup[:, h:h + 1].repeat(1, 1, 10, 1)], dim=2),
                       torch.cat([sink_v[:, h:h + 1], v_dup[:, h:h + 1].repeat(1, 1, 10, 1)], dim=2))
            for h in range(2)
        ]
        with torch.inference_mode():
            triton_enc_attend(q_dup, k_dup, v_dup, heads_short, surprise_out=surp_short, sink_tokens=sink_len)
            triton_enc_attend(q_dup, k_dup, v_dup, heads_long, surprise_out=surp_long, sink_tokens=sink_len)
        # Active visual head stays invariant (< 5% drift over 10x history growth).
        drift = abs(float(surp_long[0] - surp_short[0])) / max(float(surp_short[0]), 1e-6)
        self.assertLess(drift, 0.05)
        # Dead sink head stays strictly suppressed at both short and long horizons.
        self.assertLess(float(surp_short[1]), 0.01)
        self.assertLess(float(surp_long[1]), 0.01)

        # 4. EncodingPrefix propagates sink_tokens to both EncodeLayer and CachedLayerEncodingPlan.
        sink_pair = ((sink_k[0].contiguous(), sink_v[0].contiguous()),)
        cache = StreamingKVCache(
            sink_pair, budget_tokens=4096, frame_tokens=frame_len, recent_frames=1, group_size=64,
            dtype=dtype, compression_granularity='head', scoring_scope='frame',
            rate_policy='info_bottleneck',
        )
        ctxs = EncodingPrefix().contexts(
            cache, capture_scores=True, capture_frame_query=False,
            capture_query_stats=True, capture_prefix_surprise=True,
        )
        self.assertEqual(ctxs[0].sink_tokens, sink_len)
        self.assertEqual(ctxs[0].past.encoding_plan.sink_tokens, sink_len)
        # Execute the cached descriptor path (`pack_and_attend_cached`) and verify exact parity with ref.
        surp_cached = torch.empty((2,), device=device, dtype=torch.float32)
        with torch.inference_mode():
            triton_enc_attend(
                q_dup, k_dup, v_dup, ctxs[0].past.heads,
                plan=ctxs[0].past.encoding_plan, surprise_out=surp_cached,
            )
        ref_cached = ref_sink_decoupled_surprise(
            q_dup, k_dup, [sink_k[:, h:h + 1] for h in range(2)], sink_len,
        )
        torch.testing.assert_close(surp_cached, ref_cached, atol=3e-3, rtol=3e-3)


if __name__ == '__main__':
    unittest.main()
