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
        cfg = StreamingConfig(
            scoring_strategy='frame_info_nucleus',
            scoring_scope='frame',
            compression_granularity='head',
            rate_policy='info_bottleneck',
        )
        self.assertEqual(cfg.scoring_strategy, 'frame_info_nucleus')
        self.assertEqual(cfg.rate_policy, 'info_bottleneck')

        method = SuPrKVMethod()
        base_args = Namespace(
            model='llava_ov_7b', sample_fps=0.5, retrieve_size=64, budget_tokens=4096,
            qa_budget_tokens=4096, compression_granularity='head', scoring_strategy='frame_mean_query',
            scoring_scope='frame', frame_score_batch_size=1, rate_policy=None,
        )
        s1_args = Namespace(**{**vars(base_args), 'scoring_strategy': 'frame_info_nucleus'})
        s2_args = Namespace(**{**vars(base_args), 'rate_policy': 'info_bottleneck'})
        full_args = Namespace(**{**vars(base_args), 'scoring_strategy': 'frame_info_nucleus', 'rate_policy': 'info_bottleneck'})

        dirs = {
            method.result_dir(base_args, 'egoschema'),
            method.result_dir(s1_args, 'egoschema'),
            method.result_dir(s2_args, 'egoschema'),
            method.result_dir(full_args, 'egoschema'),
        }
        self.assertEqual(len(dirs), 4)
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


if __name__ == '__main__':
    unittest.main()
