"""HERMES differential parity tests against upstream source and runtime/CLI integration tests."""
from contextlib import redirect_stderr
import csv
from dataclasses import replace
import importlib.util
from io import StringIO
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import types
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch
import transformers.modeling_flash_attention_utils as fa_utils
from transformers import (
    LlavaOnevisionConfig,
    LlavaOnevisionForConditionalGeneration,
    LlavaOnevisionVideoProcessor,
    Qwen2Config,
    Qwen2VLVideoProcessor,
    Qwen2_5_VLConfig,
    Qwen2_5_VLForConditionalGeneration,
)

from model.hermes.config import HermesConfig
from model.hermes.pruning import (
    allocate_budget_by_depth,
    predict_next_queries,
    prune_kv_cache_by_attention,
)
from model.hermes.reindex import (
    apply_rotary_delta_1d,
    apply_rotary_delta_3d,
    apply_rotary_pos_emb_1d,
    compute_cos_sin_1d,
    compute_cos_sin_3d,
    extract_kv_tuples,
    get_cache_seq_len_per_layer,
    get_qwen2_5_vl_position_ids,
    rotary_delta,
)
from model.hermes.runtime import HermesOneVisionRuntime, HermesQwenVLRuntime
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import apply_multimodal_rotary_pos_emb
from video_qa import base, run_eval
from video_qa.hermes_offline_vqa import HermesOfflineVQA
from video_qa.hermes_stream_vqa import HermesStreamVQA
from video_qa.methods import get_method, validate_arguments


UPSTREAM_DIR = Path(__file__).resolve().parents[1] / 'HERMES'


def _load_upstream_file(rel_path: str, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, UPSTREAM_DIR / rel_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class DummyTokenizer:
    eos_token_id = 31
    padding_side = 'left'

    def __call__(self, text, **kwargs):
        ids = [3 + (ord(c) + idx) % 27 for idx, c in enumerate((text[:10] or 'q'))]
        if kwargs.get('return_tensors') == 'pt':
            return SimpleNamespace(input_ids=torch.tensor([ids], dtype=torch.long))
        return SimpleNamespace(input_ids=ids)

    def decode(self, tokens, **kwargs):
        return ' '.join(map(str, tokens))


def tiny_onevision_model_and_processor(num_layers: int = 6, max_pos: int = 4096):
    cfg = LlavaOnevisionConfig(
        text_config=Qwen2Config(
            vocab_size=32,
            hidden_size=32,
            intermediate_size=48,
            num_hidden_layers=num_layers,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=max_pos,
        ),
        vision_config=dict(
            model_type='siglip_vision_model',
            hidden_size=32,
            intermediate_size=48,
            num_hidden_layers=2,
            num_attention_heads=4,
            image_size=8,
            patch_size=2,
        ),
        vision_feature_layer=-1,
        vision_feature_select_strategy='full',
    )
    model = LlavaOnevisionForConditionalGeneration(cfg).eval()
    video_processor = LlavaOnevisionVideoProcessor(
        size={'shortest_edge': 8}, crop_size={'height': 8, 'width': 8}
    )
    processor = SimpleNamespace(tokenizer=DummyTokenizer(), video_processor=video_processor)
    return model, processor


def tiny_qwen_model_and_processor(num_layers: int = 6, max_pos: int = 4096):
    cfg = Qwen2_5_VLConfig(
        text_config=dict(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=48,
            num_hidden_layers=num_layers,
            num_attention_heads=4,
            num_key_value_heads=2,
            eos_token_id=63,
            max_position_embeddings=max_pos,
            rope_parameters=dict(rope_type='default', rope_theta=1000000.0, mrope_section=[1, 1, 2]),
        ),
        vision_config=dict(
            depth=2,
            hidden_size=16,
            intermediate_size=32,
            num_heads=2,
            patch_size=2,
            spatial_merge_size=2,
            temporal_patch_size=2,
            window_size=8,
            out_hidden_size=32,
            fullatt_block_indexes=[1],
        ),
        image_token_id=60,
        video_token_id=61,
        vision_start_token_id=58,
        vision_end_token_id=59,
    )
    model = Qwen2_5_VLForConditionalGeneration(cfg).eval()
    tok = DummyTokenizer()
    tok.eos_token_id = 63
    video_processor = Qwen2VLVideoProcessor(
        patch_size=2,
        temporal_patch_size=2,
        merge_size=2,
        size=dict(shortest_edge=64, longest_edge=256),
    )
    processor = SimpleNamespace(tokenizer=tok, video_processor=video_processor)
    return model, processor


class HermesTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.set_num_threads(1)
        torch.manual_seed(42)

    @unittest.skipUnless(
        (UPSTREAM_DIR / 'inference/llavaov_hermes.py').exists(),
        'requires supplied HERMES checkout',
    )
    def test_upstream_query_pruning_and_rope_parity(self):
        saved_modules = {
            name: sys.modules.get(name)
            for name in (
                'inference',
                'inference.abstract_hermes',
                'inference.reindex_1d',
                'inference.reindex_3d',
                'inference.llavaov_hermes',
                'inference.qwenvl_hermes',
            )
        }
        orig_prepare_fa = getattr(fa_utils, 'prepare_fa_kwargs_from_position_ids', None)
        had_orig_attr = hasattr(fa_utils, '_original_prepare_fa_kwargs')
        try:
            pkg = types.ModuleType('inference')
            pkg.__path__ = [str(UPSTREAM_DIR / 'inference')]
            sys.modules['inference'] = pkg
            sys.modules['inference.abstract_hermes'] = _load_upstream_file(
                'inference/abstract_hermes.py', 'inference.abstract_hermes'
            )
            r1d = _load_upstream_file('inference/reindex_1d.py', 'inference.reindex_1d')
            sys.modules['inference.reindex_1d'] = r1d
            r3d = _load_upstream_file('inference/reindex_3d.py', 'inference.reindex_3d')
            sys.modules['inference.reindex_3d'] = r3d
            ov_mod = _load_upstream_file('inference/llavaov_hermes.py', 'inference.llavaov_hermes')
            qwen_mod = _load_upstream_file('inference/qwenvl_hermes.py', 'inference.qwenvl_hermes')
        finally:
            # Restore global FA utils if upstream qwenvl_hermes patched it on import.
            if orig_prepare_fa is not None:
                fa_utils.prepare_fa_kwargs_from_position_ids = orig_prepare_fa
            if not had_orig_attr and hasattr(fa_utils, '_original_prepare_fa_kwargs'):
                delattr(fa_utils, '_original_prepare_fa_kwargs')
            for name, prev in saved_modules.items():
                if prev is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = prev

        UpstreamOV = ov_mod.LlavaOneVision_Hermes
        UpstreamQwen = qwen_mod.QwenVL_Hermes

        # 1. Semantic anchor query prediction parity across empty, MC, and open-ended history
        histories = [
            [],
            [('What is the person holding?', '(B)', ['A cup', 'A hammer', 'A book'])],
            [('Where are they?', 'C) In the kitchen', ['Living room', 'Garden', 'In the kitchen'])],
            [('Describe the action.', 'Walking down the street.', None)],
        ]
        for hist in histories:
            stub = SimpleNamespace(conv_history=list(hist))
            ref_ov = UpstreamOV.predict_next_question(stub)
            ref_qw = UpstreamQwen.predict_next_question(stub)
            ours = predict_next_queries(hist)
            self.assertEqual(ours, ref_ov)
            self.assertEqual(ours, ref_qw)

        # 2. Depth budget allocation parity
        for num_layers in (6, 10, 28):
            for budget in (100, 333, 6000 * num_layers):
                self.assertEqual(
                    allocate_budget_by_depth(budget, num_layers),
                    UpstreamOV.allocate_budget_by_depth(None, budget, num_layers),
                )

        # 3. Hierarchical pruning + top-down score refinement parity for both OneVision and Qwen2.5-VL
        num_layers = 10
        visual_start_idx = 5
        num_visual = 30
        q_local, q_global, q_mixed = 4, 6, 9
        attn_local = [
            torch.softmax(torch.randn(1, 4, q_local, visual_start_idx + num_visual + q_local), dim=-1)
            for _ in range(num_layers)
        ]
        attn_global = [
            torch.softmax(torch.randn(1, 4, q_global, visual_start_idx + num_visual + q_global), dim=-1)
            for _ in range(num_layers)
        ]
        attn_mixed = [
            torch.softmax(torch.randn(1, 4, q_mixed, visual_start_idx + num_visual + q_mixed), dim=-1)
            for _ in range(num_layers)
        ]
        cfg = HermesConfig(kv_size=12, short_term_ratio=0.1, long_term_ratio=0.3)

        ov_stub = SimpleNamespace(
            device=torch.device('cpu'),
            visual_start_idx=visual_start_idx,
            num_layers=num_layers,
            short_term_threshold=int(num_layers * 0.1),
            long_term_threshold=int(num_layers * 0.7),
            token_activity_cache=[None for _ in range(num_layers)],
            _get_cache_seq_len_per_layer=lambda: [visual_start_idx + num_visual] * num_layers,
            allocate_budget_by_depth=lambda tb, nl: UpstreamOV.allocate_budget_by_depth(None, tb, nl),
        )
        ref_ov_keep = UpstreamOV.prune_kv_cache_by_attention(
            ov_stub, attn_local, attn_global, attn_mixed, num_keep=12
        )
        our_ov_keep = prune_kv_cache_by_attention(
            attn_local,
            attn_global,
            attn_mixed,
            visual_start_idx=visual_start_idx,
            num_keep=12,
            config=cfg,
            family='onevision',
            device=torch.device('cpu'),
        )
        self.assertEqual(our_ov_keep, ref_ov_keep)

        qw_stub = SimpleNamespace(
            device=torch.device('cpu'),
            visual_start_idx=visual_start_idx,
            num_layers=num_layers,
            short_term_threshold=int(num_layers * 0.1),
            long_term_threshold=int(num_layers * 0.7),
            allocate_budget_by_depth=lambda tb, nl: UpstreamQwen.allocate_budget_by_depth(None, tb, nl),
        )
        ref_qw_keep = UpstreamQwen.prune_kv_cache_by_attention(
            qw_stub, attn_local, attn_global, attn_mixed, num_keep=12
        )
        our_qw_keep = prune_kv_cache_by_attention(
            attn_local,
            attn_global,
            attn_mixed,
            visual_start_idx=visual_start_idx,
            num_keep=12,
            config=cfg,
            family='qwen2_5_vl',
            device=torch.device('cpu'),
        )
        self.assertEqual(our_qw_keep, ref_qw_keep)

        # 4. 1D RoPE and 3D M-RoPE re-rotation & Qwen position grid parity
        ov_model, _ = tiny_onevision_model_and_processor()
        ov_dec = ov_model.model.language_model
        raw_k_1d = torch.randn(1, 2, 6, 8)
        old_pos_1d = torch.tensor([0, 3, 7, 11, 15, 22], dtype=torch.long)
        new_pos_1d = torch.arange(6, dtype=torch.long)
        cos_old, sin_old = compute_cos_sin_1d(ov_dec, old_pos_1d, torch.float32, torch.device('cpu'))
        cos_new, sin_new = compute_cos_sin_1d(ov_dec, new_pos_1d, torch.float32, torch.device('cpu'))
        cd, sd = rotary_delta(cos_old, sin_old, cos_new, sin_new)
        ref_cd, ref_sd = r1d.rotary_delta(cos_old, sin_old, cos_new, sin_new)
        torch.testing.assert_close(cd, ref_cd, rtol=0, atol=0)
        torch.testing.assert_close(sd, ref_sd, rtol=0, atol=0)
        k_at_old = apply_rotary_pos_emb_1d(raw_k_1d, cos_old, sin_old)
        k_at_new = apply_rotary_pos_emb_1d(raw_k_1d, cos_new, sin_new)
        k_rerotated = apply_rotary_delta_1d(k_at_old, cd, sd)
        ref_k_rerotated = r1d.apply_rotary_delta_to_keys_only(k_at_old, ref_cd, ref_sd)
        torch.testing.assert_close(k_rerotated, ref_k_rerotated, rtol=0, atol=0)
        torch.testing.assert_close(k_rerotated, k_at_new, rtol=1e-5, atol=1e-5)

        qw_model, _ = tiny_qwen_model_and_processor()
        qw_dec = qw_model.model.language_model
        grid_ref = qwen_mod.get_qwen2_5_vl_position_ids(
            [2, 8, 8], 32, offset=5, vision_config=qw_model.config.vision_config, sample_fps=0.5
        )
        grid_ours = get_qwen2_5_vl_position_ids(
            [2, 8, 8], 32, offset=5, vision_config=qw_model.config.vision_config, sample_fps=0.5
        )
        torch.testing.assert_close(grid_ours, grid_ref, rtol=0, atol=0)

        raw_k_3d = torch.randn(1, 2, 6, 8)
        old_pos_3d = grid_ours[:, [0, 3, 9, 14, 21, 30]]
        new_pos_3d = torch.arange(6, dtype=torch.float32).unsqueeze(0).expand(3, -1).clone()
        cos_old_3d, sin_old_3d = compute_cos_sin_3d(qw_dec, old_pos_3d, torch.float32, torch.device('cpu'))
        cos_new_3d, sin_new_3d = compute_cos_sin_3d(qw_dec, new_pos_3d, torch.float32, torch.device('cpu'))
        cd3, sd3 = rotary_delta(cos_old_3d, sin_old_3d, cos_new_3d, sin_new_3d)
        mrope_sec = (1, 1, 2)
        _, k3_old = apply_multimodal_rotary_pos_emb(raw_k_3d, raw_k_3d, cos_old_3d, sin_old_3d, list(mrope_sec))
        _, k3_new = apply_multimodal_rotary_pos_emb(raw_k_3d, raw_k_3d, cos_new_3d, sin_new_3d, list(mrope_sec))
        k3_rerot = apply_rotary_delta_3d(k3_old, cd3, sd3, mrope_sec)
        ref_k3_rerot = r3d.apply_rotary_delta_to_keys_only(k3_old, cd3, sd3, list(mrope_sec))
        torch.testing.assert_close(k3_rerot, ref_k3_rerot, rtol=0, atol=0)
        torch.testing.assert_close(k3_rerot, k3_new, rtol=1e-5, atol=1e-5)

    @torch.inference_mode()
    def test_onevision_runtime_compaction_streaming_and_history(self):
        # 6 layers with short_term_ratio=0.2 (layer 0), mid-term (layers 1..3), long_term_ratio=0.34 (layers 4..5)
        model, processor = tiny_onevision_model_and_processor(num_layers=6, max_pos=4096)
        cfg = HermesConfig(
            kv_size=10,
            encode_chunk_size=2,
            short_term_ratio=0.2,
            long_term_ratio=0.34,
        )
        frames = np.stack([np.full((8, 8, 3), i * 35, dtype=np.uint8) for i in range(5)])

        # 1. Offline mode (streaming=False): always compacts positions left to 0..len-1
        offline_rt = HermesOneVisionRuntime(model, processor, cfg, streaming=False)
        offline_rt.encode_video(frames)
        init_len = offline_rt.visual_start_idx
        lens_offline = offline_rt._get_cache_seq_len_per_layer()
        # 5 frames * 4 tokens/frame = 20 visual tokens > kv_size=10:
        # short/mid-term keep init_len + 10; long-term keep init_len + 9 + 1 folded summary = init_len + 10.
        self.assertEqual(lens_offline, [init_len + 10] * 6)
        for layer_idx in range(6):
            torch.testing.assert_close(
                offline_rt._position_ids_cache[layer_idx],
                torch.arange(init_len + 10, dtype=torch.long),
            )

        # Verify layer-routed pseudo_forward matches full 3-pass _compute_attention_scores_manually bitwise
        ref_rt = HermesOneVisionRuntime(model, processor, cfg, streaming=False)
        ref_rt.encode_init_prompt()
        ref_rt.encode_video_chunk(frames[:2])
        ref_rt.encode_video_chunk(frames[2:4])
        loc_q, glob_q = ref_rt.predict_next_question()
        mix_q = f'{loc_q}; {glob_q}'
        a_loc = ref_rt._compute_attention_scores_manually(
            torch.as_tensor([ref_rt.tokenizer(loc_q).input_ids]), ref_rt.kv_cache
        )
        a_glob = ref_rt._compute_attention_scores_manually(
            torch.as_tensor([ref_rt.tokenizer(glob_q).input_ids]), ref_rt.kv_cache
        )
        a_mix = ref_rt._compute_attention_scores_manually(
            torch.as_tensor([ref_rt.tokenizer(mix_q).input_ids]), ref_rt.kv_cache
        )
        keep = ref_rt.prune_kv_cache_by_attention(a_loc, a_glob, a_mix, num_keep=cfg.kv_size)
        ref_rt.apply_kv_cache_pruning_strict(keep)

        fast_rt = HermesOneVisionRuntime(model, processor, cfg, streaming=False)
        fast_rt.encode_init_prompt()
        fast_rt.encode_video_chunk(frames[:2])
        fast_rt.encode_video_chunk(frames[2:4])
        fast_rt.predict_and_compress()
        for (rk, rv), (fk, fv) in zip(extract_kv_tuples(ref_rt.kv_cache), extract_kv_tuples(fast_rt.kv_cache)):
            torch.testing.assert_close(fk, rk, rtol=0, atol=0)
            torch.testing.assert_close(fv, rv, rtol=0, atol=0)
        ref_rt.close()
        fast_rt.close()

        # 2. Streaming mode (streaming=True): preserves logical non-compacted positions & matches batch
        stream_rt = HermesOneVisionRuntime(model, processor, cfg, streaming=True)
        for idx, frame in enumerate(frames):
            stream_rt.append_frame(frame, float(idx))
        stream_rt.flush()
        self.assertEqual(stream_rt._get_cache_seq_len_per_layer(), [init_len + 10] * 6)
        # Logical position max exceeds compacted length because pruned gaps are not shifted left
        self.assertGreater(int(stream_rt._position_ids_cache[-1][-1].item()), init_len + 10)

        batch_stream_rt = HermesOneVisionRuntime(model, processor, cfg, streaming=True)
        batch_stream_rt.encode_video(frames)
        for (sk, sv), (bk, bv) in zip(
            extract_kv_tuples(stream_rt.kv_cache), extract_kv_tuples(batch_stream_rt.kv_cache)
        ):
            torch.testing.assert_close(sk, bk, rtol=0, atol=0)
            torch.testing.assert_close(sv, bv, rtol=0, atol=0)
        batch_stream_rt.close()

        # Multi-turn QA records MC history, truncates Q&A tokens, and conditions next anchor query
        pre_lens = stream_rt._get_cache_seq_len_per_layer()
        pre_pos = [p.clone() for p in stream_rt._position_ids_cache]
        mc_formatted = 'Question: What tool?\nOptions:\n(A) Hammer\n(B) Wrench\nOnly give the best option.'
        mc_inputs = {
            'question': 'What tool?',
            'formatted_question': mc_formatted,
            'prompt': stream_rt.get_prompt(mc_formatted, mc=True),
        }
        ans1 = stream_rt.question_answering(mc_inputs, max_new_tokens=3)
        self.assertTrue(ans1)
        self.assertEqual(stream_rt._get_cache_seq_len_per_layer(), pre_lens)
        for p_after, p_before in zip(stream_rt._position_ids_cache, pre_pos):
            torch.testing.assert_close(p_after, p_before, rtol=0, atol=0)
        self.assertEqual(len(stream_rt.conv_history), 1)
        self.assertEqual(stream_rt.conv_history[0][0], 'What tool?')
        self.assertIsNotNone(stream_rt.conv_history[0][2])
        loc_after, glob_after = stream_rt.predict_next_question()
        self.assertIn('Question: What tool?', loc_after)
        self.assertIn('Context summary: Question: What tool?', glob_after)

        # Exception during generation must still truncate KV cache and clear per-layer position overrides
        with patch.object(model.lm_head, 'forward', side_effect=RuntimeError('boom')):
            with self.assertRaisesRegex(RuntimeError, 'boom'):
                stream_rt.question_answering(mc_inputs, max_new_tokens=2)
        self.assertEqual(stream_rt._get_cache_seq_len_per_layer(), pre_lens)
        self.assertEqual(stream_rt._layer_position_ids, {})

        # Zero-frame cutoff (end_time=0) answers cleanly from init prompt
        stream_rt.reset()
        self.assertEqual(stream_rt.calc_kv_cache_memory(), 0)
        self.assertTrue(stream_rt.question_answering({'question': 'hi?', 'prompt': stream_rt.get_prompt('hi?')}, max_new_tokens=2))

        # Closing removes all forward pre-hooks from decoder layers
        offline_rt.close()
        stream_rt.close()
        self.assertTrue(all(len(layer._forward_pre_hooks) == 0 for layer in model.model.language_model.layers))

        # Compaction threshold trigger in streaming=True when max_position_embeddings is small
        small_pos_model, small_proc = tiny_onevision_model_and_processor(num_layers=4, max_pos=1040)
        compact_rt = HermesOneVisionRuntime(small_pos_model, small_proc, cfg, streaming=True)
        compact_rt.encode_video(frames)
        # compact_threshold = 1040 - 1024 = 16; after 20 visual tokens max_pos > 16 -> shifts left!
        self.assertEqual(
            int(compact_rt._position_ids_cache[0][-1].item()),
            compact_rt.visual_start_idx + 10 - 1,
        )
        compact_rt.close()

    @torch.inference_mode()
    def test_qwen2_5_vl_runtime_3d_mrope_pruning_and_qa(self):
        orig_prepare_fa = fa_utils.prepare_fa_kwargs_from_position_ids
        model, processor = tiny_qwen_model_and_processor(num_layers=6, max_pos=4096)
        cfg = HermesConfig(
            kv_size=18,
            encode_chunk_size=2,
            short_term_ratio=0.2,
            long_term_ratio=0.34,
        )
        frames = np.random.default_rng(7).integers(0, 256, size=(5, 16, 16, 3), dtype=np.uint8)

        for streaming in (False, True):
            with self.subTest(streaming=streaming):
                rt = HermesQwenVLRuntime(model, processor, cfg, sample_fps=0.5, streaming=streaming)
                for idx, frame in enumerate(frames):
                    rt.append_frame(frame, float(idx * 2.0))
                inputs = {'question': 'what happens?', 'prompt': rt.get_prompt('what happens?')}
                answer = rt.question_answering(inputs, max_new_tokens=3)
                self.assertTrue(answer)
                init_len = rt.visual_start_idx
                self.assertEqual(
                    get_cache_seq_len_per_layer(rt.kv_cache, 6),
                    [init_len + 18] * 6,
                )
                for layer_idx in range(6):
                    self.assertEqual(rt._position_ids_cache[layer_idx].shape, (3, init_len + 18))

                # Follow-up chunk + second question exercises ragged/offset 3D M-RoPE continuation
                rt.append_frame(frames[0], 10.0)
                answer2 = rt.question_answering(inputs, max_new_tokens=2)
                self.assertTrue(answer2)
                self.assertEqual(len(rt.conv_history), 2)

                # Zero-frame reset check
                rt.reset()
                self.assertTrue(rt.question_answering(inputs, max_new_tokens=2))
                rt.close()

        self.assertIs(fa_utils.prepare_fa_kwargs_from_position_ids, orig_prepare_fa)
        self.assertTrue(all(len(layer._forward_pre_hooks) == 0 for layer in model.model.language_model.layers))

    @unittest.skipUnless(torch.cuda.is_available(), 'requires CUDA')
    @torch.inference_mode()
    def test_cuda_fp16_onevision_and_qwen_round_trip(self):
        ov_model, ov_proc = tiny_onevision_model_and_processor(num_layers=4)
        ov_model = ov_model.to(device='cuda:0', dtype=torch.float16).eval()
        ov_cfg = HermesConfig(kv_size=8, encode_chunk_size=2, short_term_ratio=0.25, long_term_ratio=0.25)
        ov_rt = HermesOneVisionRuntime(ov_model, ov_proc, ov_cfg, streaming=True)
        for i in range(4):
            ov_rt.append_frame(np.full((8, 8, 3), i * 40, dtype=np.uint8), float(i))
        ov_ans = ov_rt.question_answering(
            {'question': 'describe', 'prompt': ov_rt.get_prompt('describe')}, max_new_tokens=3
        )
        self.assertTrue(ov_ans)
        self.assertGreater(ov_rt.calc_kv_cache_memory(), 0)
        ov_rt.close()

        qw_model, qw_proc = tiny_qwen_model_and_processor(num_layers=4)
        qw_model = qw_model.to(device='cuda:0', dtype=torch.float16).eval()
        qw_cfg = HermesConfig(kv_size=16, encode_chunk_size=2, short_term_ratio=0.25, long_term_ratio=0.25)
        qw_rt = HermesQwenVLRuntime(qw_model, qw_proc, qw_cfg, sample_fps=0.5, streaming=False)
        rng = np.random.default_rng(11)
        for i in range(3):
            qw_rt.append_frame(rng.integers(0, 256, size=(16, 16, 3), dtype=np.uint8), float(i))
        qw_ans = qw_rt.question_answering(
            {'question': 'describe', 'prompt': qw_rt.get_prompt('describe')}, max_new_tokens=3
        )
        self.assertTrue(qw_ans)
        qw_rt.close()

    def test_cli_worker_dispatch_csv_and_dry_run(self):
        method = get_method('hermes')

        # Foreign flags must be rejected
        for flag, val in (('--budget_tokens', '8'), ('--segment_mode', 'semantic'), ('--clip_frame_num', '8')):
            args = run_eval.build_parser().parse_args(['--method', 'hermes', '--dataset', 'rvs_ego', flag, val])
            with self.assertRaises(ValueError):
                validate_arguments(args, method)
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                base.build_parser('hermes').parse_args(['--anno_path', 'u', '--save_dir', 'u', flag, val])

        # Unsupported Video-LLaVA backbone must be rejected
        bad_model = run_eval.build_parser().parse_args([
            '--method', 'hermes', '--model', 'video_llava_7b', '--dataset', 'rvs_ego'
        ])
        with self.assertRaises(ValueError):
            validate_arguments(bad_model, method)

        # Auto streaming resolves False on offline datasets and True on streaming datasets
        offline_args = run_eval.build_parser().parse_args([
            '--method', 'hermes', '--model', 'llava_ov_7b', '--dataset', 'egoschema',
            '--kv_size', '4096', '--encode_chunk_size', '8',
        ])
        validate_arguments(offline_args, method)
        self.assertEqual(offline_args.sample_fps, 0.5)
        self.assertFalse(method.resolved_streaming(offline_args))
        offline_worker = base.build_parser('hermes').parse_args([
            '--model', 'llava_ov_7b', '--anno_path', 'unused', '--save_dir', 'unused',
            *method.worker_arguments(offline_args),
        ])
        self.assertFalse(method.resolved_streaming(offline_worker))
        self.assertEqual(replace(method.config(offline_worker), streaming='auto'), method.config(offline_args))

        stream_args = run_eval.build_parser().parse_args([
            '--method', 'hermes', '--model', 'qwen2_5_vl_7b', '--dataset', 'rvs_ego',
            '--kv_size', '6000',
        ])
        validate_arguments(stream_args, method)
        self.assertTrue(method.resolved_streaming(stream_args))
        stream_worker = base.build_parser('hermes').parse_args([
            '--model', 'qwen2_5_vl_7b', '--anno_path', 'unused', '--save_dir', 'unused',
            *method.worker_arguments(stream_args),
        ])
        self.assertTrue(method.resolved_streaming(stream_worker))

        # Direct OfflineVQA vs StreamVQA worker defaults resolve streaming=False vs True
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            video_npy = root / 'video.npy'
            np.save(video_npy, np.zeros((6, 4, 4, 3), dtype=np.uint8))
            sample = dict(
                video_id='v1',
                video_path=str(video_npy),
                conversations=[
                    dict(question='q1?', answer='a1', end_time=2),
                    dict(question='q2?', answer='a2', end_time=4),
                ],
            )
            anno_file = root / 'anno.json'
            anno_file.write_text(json.dumps([sample]))
            for worker_cls, expected_stream in ((HermesStreamVQA, 'true'), (HermesOfflineVQA, 'false')):
                out_dir = root / worker_cls.__name__
                mock_rt = Mock()
                mock_rt.get_prompt.side_effect = lambda q, mc=False: q
                mock_rt.question_answering.side_effect = ['pred1', 'pred2']
                with patch.object(method, 'load', return_value=(mock_rt, None)):
                    base.work(worker_cls, method='hermes', argv=[
                        '--anno_path', str(anno_file), '--save_dir', str(out_dir), '--sample_fps', '1',
                    ])
                with (out_dir / '1_0.csv').open(newline='') as f:
                    rows = list(csv.DictReader(f))
                self.assertEqual(len(rows), 2)
                self.assertEqual(rows[0]['method'], 'hermes')
                self.assertEqual(rows[0]['kv_size'], '6000')
                self.assertEqual(rows[0]['streaming'], expected_stream)
                self.assertEqual([r['pred_answer'] for r in rows], ['pred1', 'pred2'])

        # Verify run_methods.sh --dry-run accepts hermes
        repo_root = Path(__file__).resolve().parents[1]
        proc = subprocess.run(
            ['bash', str(repo_root / 'run_methods.sh'), '--dry-run', '-d', 'rvs_ego', 'hermes'],
            check=True, capture_output=True, text=True,
        )
        self.assertIn('--method hermes', proc.stdout)
        self.assertIn('--kv_size 6000', proc.stdout)
        self.assertIn('--dataset rvs_ego', proc.stdout)

    def test_help_and_parser_do_not_import_hermes_runtime(self):
        script = (
            'import sys\n'
            'from video_qa import run_eval, base\n'
            'run_eval.build_parser()\n'
            "base.build_parser('hermes')\n"
            "assert 'model.hermes.runtime' not in sys.modules\n"
            "assert 'model.hermes.reindex' not in sys.modules\n"
        )
        subprocess.run([sys.executable, '-c', script], check=True, capture_output=True, text=True)


if __name__ == '__main__':
    unittest.main()
