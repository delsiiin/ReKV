"""Tiny real Qwen2.5-VL models: no checkpoint downloads required."""
import copy
from dataclasses import asdict
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration, Qwen2VLVideoProcessor
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import apply_multimodal_rotary_pos_emb

from model.rekv.qwen2_5_vl_vision import frame_features
from model.rekv.patch import patch_hf
from model.rekv.qwen2_5_vl_rekv import Qwen2_5_VL_ReKV
from model.suprkv.onevision import native_decoder
from model.suprkv.qwen2_5_vl import Qwen2_5_VLEngine, Qwen2_5_VLSummarizer
from model.suprkv.rotary import build_video_mrope_positions, rotate_at, rotate_at_3d, rotate_temporal_delta
from model.suprkv.runtime import StreamingConfig, StreamingRuntime
from video_qa import base, run_eval
from video_qa.methods.rekv import ReKVMethod
from video_qa.methods.suprkv import make_config
from video_qa.model_paths import MODEL_PATHS
from model.video_backbone import model_family


class Tokenizer:
    eos_token_id = 63

    def __init__(self):
        self.texts = []

    def __call__(self, text, return_tensors=None, **kwargs):
        self.texts.append(text)
        ids = [1, 2, 3]
        return SimpleNamespace(input_ids=torch.tensor([ids]) if return_tensors else ids)

    def decode(self, ids, **kwargs):
        return 'a person walks'


def tiny_config():
    return Qwen2_5_VLConfig(
        text_config=dict(vocab_size=64, hidden_size=32, intermediate_size=48,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
            eos_token_id=63, max_position_embeddings=4096,
            rope_parameters=dict(rope_type='default', rope_theta=1000000., mrope_section=[1, 1, 2])),
        vision_config=dict(depth=2, hidden_size=16, intermediate_size=32, num_heads=2,
            patch_size=2, spatial_merge_size=2, temporal_patch_size=2, window_size=8,
            out_hidden_size=32, fullatt_block_indexes=[1]),
        image_token_id=60, video_token_id=61, vision_start_token_id=58, vision_end_token_id=59)


def processor():
    return SimpleNamespace(tokenizer=Tokenizer(), video_processor=Qwen2VLVideoProcessor(
        patch_size=2, temporal_patch_size=2, merge_size=2,
        size=dict(shortest_edge=64, longest_edge=256)))


class QwenSupportTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        self.frames = torch.randint(0, 256, (3, 32, 48, 3), dtype=torch.uint8)

    @torch.inference_mode()
    def test_frame_blocks_are_independent_of_chunking_and_aspect_ratio(self):
        model = Qwen2_5_VLForConditionalGeneration(tiny_config()).eval()
        proc = processor()
        batched = frame_features(model, proc, self.frames)
        separate = torch.cat([frame_features(model, proc, frame[None]) for frame in self.frames])
        self.assertEqual(batched.shape, (3, 196, 32))
        torch.testing.assert_close(batched, separate)
        portrait = self.frames.transpose(1, 2)
        self.assertEqual(frame_features(model, proc, portrait).shape, batched.shape)
        with self.assertRaisesRegex(ValueError, 'nonempty RGB'):
            frame_features(model, proc, self.frames[:0])

    @torch.inference_mode()
    def test_rekv_decoder_matches_native_text_and_incremental_generation(self):
        native = Qwen2_5_VLForConditionalGeneration(tiny_config()).eval().model.language_model
        decoder = copy.deepcopy(native)
        patch_hf(decoder, n_init=3, n_local=32, topk=2, chunk_size=1,
                 block_size=2, max_cached_block=4, exc_block_size=2, fattn=False)
        cache = tuple((torch.empty(1, 2, 0, 8), torch.empty(1, 2, 0, 8)) for _ in decoder.layers)
        ids = torch.tensor([[1, 2, 3, 4]])
        expected = native(ids, use_cache=False).last_hidden_state
        output = decoder(ids[:, :3], past_key_values=cache, use_cache=True)
        output = decoder(ids[:, 3:], past_key_values=output.past_key_values, use_cache=True)
        torch.testing.assert_close(output.last_hidden_state, expected[:, -1:], atol=2e-6, rtol=2e-5)
        with native_decoder(decoder):
            torch.testing.assert_close(decoder(ids, use_cache=False).last_hidden_state, expected)

    @torch.inference_mode()
    def test_rekv_multimodal_reload_and_chunk_window(self):
        options = dict(processor=processor(), n_frame_tokens=196, init_prompt_ids=[1, 2, 3],
                       n_local=392, topk=2, chunk_size=1)
        model = Qwen2_5_VL_ReKV(tiny_config(), **options).eval()
        expected = frame_features(model, model.processor, self.frames)
        with tempfile.TemporaryDirectory() as path:
            model.save_pretrained(path)
            # Standalone generation_config.json (without _from_model_config=True) matches Qwen2.5-VL.
            with open(f'{path}/generation_config.json', 'w', encoding='utf-8') as handle:
                handle.write('{"do_sample": true, "eos_token_id": 63}\n')
            tensor_options = dict(options, init_prompt_ids=torch.tensor([[1, 2, 3]]))
            restored, info = Qwen2_5_VL_ReKV.from_pretrained(
                path, local_files_only=True, output_loading_info=True, **tensor_options)
            self.assertFalse(info['missing_keys'])
            self.assertFalse(info['unexpected_keys'])
            self.assertFalse(hasattr(restored.generation_config, 'init_prompt_ids'))
            self.assertFalse(hasattr(restored.generation_config, 'processor'))
            torch.testing.assert_close(frame_features(restored, restored.processor, self.frames), expected)
        # A caller's 64-frame chunk must be split before exceeding the local window.
        with patch.object(model, '_encode_video_chunk') as encode, \
                patch.object(model, 'calc_memory_usage', return_value=0):
            model.encode_video(self.frames, encode_chunk_size=64)
        self.assertEqual([call.args[0].shape[0] for call in encode.call_args_list], [2, 1])
        self.assertTrue(model.get_prompt('which?', mc=True).startswith('<|vision_end|>'))
        self.assertTrue(model.get_prompt('which?', mc=True).endswith('Best option: ('))

    @torch.inference_mode()
    def test_3d_mrope_rotary_matches_huggingface_apply_multimodal_rotary_pos_emb(self):
        model = Qwen2_5_VLForConditionalGeneration(tiny_config()).eval()
        decoder = model.model.language_model
        rope = SimpleNamespace(inv_freq=decoder.rotary_emb.inv_freq.clone(),
                               distance_scale=1.0, mrope_section=(1, 1, 2))
        positions_3d = build_video_mrope_positions(t_pos=7, grid_h=3, grid_w=4, spatial_start=3, device='cpu')
        q = torch.randn(1, 4, 12, 8)
        k = torch.randn(1, 2, 12, 8)
        cos, sin = decoder.rotary_emb(torch.empty(1, 12, 32), positions_3d.unsqueeze(1))
        ref_q, ref_k = apply_multimodal_rotary_pos_emb(q, k, cos, sin, [1, 1, 2])
        got_q = rotate_at_3d(q, positions_3d, rope)
        got_k = rotate_at_3d(k, positions_3d, rope)
        torch.testing.assert_close(got_q, ref_q, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(got_k, ref_k, atol=1e-5, rtol=1e-5)
        # Temporal delta must match rotating directly to t_pos + delta_t and leave spatial dims unchanged.
        shifted_pos = positions_3d.clone()
        shifted_pos[0] += -4
        expected_shifted = rotate_at_3d(k, shifted_pos, rope)
        actual_shifted = rotate_temporal_delta(got_k, -4, rope)
        torch.testing.assert_close(actual_shifted, expected_shifted, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(actual_shifted[..., 1:4], got_k[..., 1:4], atol=0, rtol=0)
        torch.testing.assert_close(actual_shifted[..., 5:8], got_k[..., 5:8], atol=0, rtol=0)
        # Text tokens (t == h == w): 1D rotate_at matches 3D M-RoPE identically.
        text_pos = torch.arange(20, 25)
        torch.testing.assert_close(
            rotate_at(q[:, :, :5], text_pos, rope),
            rotate_at_3d(q[:, :, :5], text_pos.unsqueeze(0).expand(3, -1), rope),
            atol=1e-6, rtol=1e-6,
        )

    @torch.inference_mode()
    def test_suprkv_qwen2_5_vl_uncompressed_matches_native_decoder_with_3d_mrope(self):
        frames = torch.randint(0, 256, (4, 16, 24, 3), dtype=torch.uint8)
        native_model = Qwen2_5_VLForConditionalGeneration(tiny_config()).eval()
        suprkv_model = copy.deepcopy(native_model)
        proc = processor()
        config = StreamingConfig(model_family='qwen2_5_vl', device='cpu',
            budget_tokens=4096, recent_frames=1, topk=8, group_size=8,
            scoring_strategy='frame_mean_query', max_new_tokens=3)
        raw_cfg = asdict(config)
        raw_cfg['compression_enabled'] = False
        engine = Qwen2_5_VLEngine(raw_cfg, model=suprkv_model, processor=proc)

        # Stream 4 frames at 0.5 fps (timestamps 0, 2, 4, 6 -> 2 temporal patches).
        for idx in range(4):
            engine.append_frame(frames[idx].numpy(), float(idx * 2))
        self.assertEqual(engine.cache.next_id, 2)
        self.assertEqual(len(engine._pending_frames), 0)
        f0, f1 = engine.cache.frames[0], engine.cache.frames[1]
        t_step = int(round(4.0 * engine.tokens_per_second))
        self.assertEqual(f0.rope_start, engine.sink_tokens + 0)
        self.assertEqual(f1.rope_start, engine.sink_tokens + t_step)
        self.assertIsNotNone(f0.grid_hw)
        self.assertLess(f0.grid_hw[0], f0.grid_hw[1])  # 16x24 landscape aspect ratio preserved.

        # Build the exact native decoder input with the same 2 temporal patches and 3D M-RoPE positions.
        feat0, _, hw0 = engine._encode_clip_features([frames[0], frames[1]])
        feat1, _, hw1 = engine._encode_clip_features([frames[2], frames[3]])
        self.assertEqual(hw0, hw1)
        sink_len = engine.prefix.shape[1]
        prompt_ids = engine._question_ids('<|vision_end|>\nwhat?<|im_end|>\n<|im_start|>assistant\n')
        embed = native_model.model.language_model.get_input_embeddings()
        native_embeds = torch.cat([embed(engine.prefix), feat0, feat1, embed(prompt_ids)], dim=1)
        pos_prefix = torch.arange(sink_len).view(1, -1).expand(3, -1)
        pos_f0 = build_video_mrope_positions(sink_len + 0, hw0[0], hw0[1], sink_len, 'cpu')
        pos_f1 = build_video_mrope_positions(sink_len + t_step, hw1[0], hw1[1], sink_len, 'cpu')
        qa_start = max(sink_len + t_step, sink_len + max(hw0) - 1) + 1
        pos_prompt = torch.arange(qa_start, qa_start + prompt_ids.shape[1]).view(1, -1).expand(3, -1)
        native_pos = torch.cat([pos_prefix, pos_f0, pos_f1, pos_prompt], dim=1).unsqueeze(1)
        native_out = native_model.model.language_model(
            inputs_embeds=native_embeds, position_ids=native_pos, use_cache=True, return_dict=True)
        native_logits = native_model.lm_head(native_out.last_hidden_state[:, -1:])

        # Run SuPr-KV QA retrieval + prompt prefill and compare final-token logits directly.
        snapshot = engine.cache.acquire_snapshot(1)
        hits = set()
        from model.suprkv.attention import RetrieveLayer
        q_ids = engine._question_ids('what?')
        contexts = [RetrieveLayer(snapshot, layer, 8, hits,
                                  max_position_embeddings=engine.decoder.config.max_position_embeddings,
                                  qa_reserved_tokens=prompt_ids.shape[1] + 3)
                    for layer in range(len(engine.decoder.layers))]
        ret = engine.decoder(input_ids=q_ids, past_key_values=contexts, use_cache=True, return_dict=True)
        supr_out = engine.decoder(input_ids=prompt_ids, past_key_values=ret.past_key_values,
                                  use_cache=True, return_dict=True)
        supr_logits = engine.model.lm_head(supr_out.last_hidden_state[:, -1:])
        engine.cache.release_snapshot(1)
        torch.testing.assert_close(supr_logits, native_logits, atol=1e-4, rtol=1e-4)

    @torch.inference_mode()
    def test_suprkv_qwen2_5_vl_dynamic_aspect_ratio_odd_flush_and_overflow_compaction(self):
        model = Qwen2_5_VLForConditionalGeneration(tiny_config()).eval()
        proc = processor()
        config = StreamingConfig(model_family='qwen2_5_vl', device='cpu',
            budget_tokens=4096, recent_frames=1, topk=4, group_size=8,
            scoring_strategy='frame_mean_query', scoring_scope='frame',
            compression_granularity='head', max_new_tokens=2)
        engine = Qwen2_5_VLEngine(asdict(config), model=model, processor=proc)
        with StreamingRuntime(config, lambda _: engine) as runtime:
            # Landscape video (16x24): 3 frames -> 1 full pair + 1 buffered until ask().
            landscape = torch.randint(0, 256, (3, 16, 24, 3), dtype=torch.uint8)
            runtime.append_frame(landscape[0].numpy(), 0.0)
            self.assertEqual(engine.cache.next_id, 0)
            self.assertEqual(runtime.memory_stats()['pending_frames'], 1)
            runtime.append_frame(landscape[1].numpy(), 2.0)
            self.assertEqual(engine.cache.next_id, 1)
            self.assertEqual(runtime.memory_stats()['pending_frames'], 0)
            runtime.append_frame(landscape[2].numpy(), 4.0)
            self.assertEqual(engine.cache.next_id, 1)
            self.assertEqual(runtime.memory_stats()['pending_frames'], 1)
            # Asking with an odd buffered tail flushes without lookahead.
            ans = runtime.ask('what?')
            self.assertEqual(ans['answer'], 'a person walks')
            self.assertEqual(engine.cache.next_id, 2)
            self.assertEqual(runtime.memory_stats()['pending_frames'], 0)
            hw_land = engine.cache.frames[0].grid_hw
            self.assertLess(hw_land[0], hw_land[1])

            # Reset and feed a portrait video (24x16) with huge timestamps to exercise overflow t-compaction.
            runtime.reset()
            engine.decoder.config.max_position_embeddings = 64
            portrait = torch.randint(0, 256, (4, 24, 16, 3), dtype=torch.uint8)
            for idx, ts in enumerate((0.0, 2.0, 100.0, 102.0)):
                runtime.append_frame(portrait[idx].numpy(), ts)
            hw_port = engine.cache.frames[0].grid_hw
            self.assertGreater(hw_port[0], hw_port[1])
            self.assertEqual(hw_port, (hw_land[1], hw_land[0]))
            self.assertEqual(runtime.ask('describe')['answer'], 'a person walks')
            snapshot = engine.cache.acquire_snapshot(99)
            deltas, qa_start = snapshot._mrope_layout(
                engine.sink_tokens, snapshot.frames, max_position_embeddings=64, reserved_tokens=10)
            engine.cache.release_snapshot(99)
            self.assertNotEqual(deltas[1], 0)
            self.assertLessEqual(qa_start + 10, 64)

    @torch.inference_mode()
    def test_native_summary_preserves_spatial_positions_and_decode_offset(self):
        model = Qwen2_5_VLForConditionalGeneration(tiny_config()).eval()
        proc = processor()
        summary = Qwen2_5_VLSummarizer(model, proc, 'tiny')
        features = list(frame_features(model, proc, self.frames).split(1))
        frames = [dict(index=i, timestamp=float(i * 2), t_start=float(i * 2), grid_hw=(14, 14)) for i in range(3)]
        inputs, positions = summary._inputs_and_positions(features, frames)
        self.assertEqual(inputs.shape[1], summary.context_length(features, frames))
        self.assertFalse(torch.equal(positions[0], positions[1]))
        self.assertFalse(torch.equal(positions[1], positions[2]))
        calls = []
        def record(module, args, kwargs):
            calls.append(kwargs['position_ids'].clone())
        handle = model.model.language_model.register_forward_pre_hook(record, with_kwargs=True)
        try:
            # Keep generation going so the continuation position is exercised.
            proc.tokenizer.eos_token_id = -1
            summary.generate(features, frames, 3, lambda: None)
        finally:
            handle.remove()
        torch.testing.assert_close(calls[0], positions)
        self.assertTrue(torch.all(calls[1] == positions.max() + 1))
        self.assertTrue(torch.all(calls[2] == positions.max() + 2))

    @torch.inference_mode()
    def test_suprkv_summary_and_frame_query_compress_answer_resume_reset(self):
        frames = torch.randint(0, 256, (6, 16, 24, 3), dtype=torch.uint8)
        for strategy in ('summary', 'frame_mean_query'):
            for granularity in ('layer', 'head'):
                with self.subTest(strategy=strategy, granularity=granularity):
                    config = StreamingConfig(model_family='qwen2_5_vl', device='cpu',
                        budget_tokens=1200, recent_frames=1, topk=2, group_size=8,
                        min_segment_frames=2, max_segment_frames=2,
                        summary_max_new_tokens=2, max_new_tokens=2,
                        scoring_strategy=strategy, scoring_scope='segment',
                        compression_granularity=granularity, rate_policy='legacy')
                    model = Qwen2_5_VLForConditionalGeneration(tiny_config()).eval()
                    proc = processor()
                    engine = Qwen2_5_VLEngine(asdict(config), model=model, processor=proc)
                    with StreamingRuntime(config, lambda _: engine) as runtime:
                        for i in range(4):
                            runtime.append_frame(frames[i].numpy(), float(i * 2))
                        stats = runtime.close_segment()
                        self.assertEqual(stats['summary_failures'], 0)
                        self.assertEqual(engine.cache.next_id, 2)
                        self.assertLessEqual(stats['persistent_bytes'], stats['budget_bytes'])
                        self.assertEqual(runtime.ask('what happens?')['answer'], 'a person walks')
                        self.assertIn(runtime.get_prompt('what happens?'), proc.tokenizer.texts)
                        self.assertFalse(engine.cache.snapshots)
                        runtime.append_frame(frames[4].numpy(), 8.)
                        runtime.close_segment()
                        self.assertEqual(engine.cache.next_id, 3)
                        runtime.reset()
                        self.assertEqual(engine.cache.next_id, 0)
                        self.assertEqual(runtime.memory_stats()['retained_frames'], 0)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required for ragged/packed M-RoPE parity')
    @torch.inference_mode()
    def test_suprkv_qwen2_5_vl_cuda_ragged_packed_and_dense_parity(self):
        frames = torch.randint(0, 256, (6, 16, 24, 3), dtype=torch.uint8)
        for dtype in (torch.float16, torch.bfloat16):
            for overflow in (False, True):
                for budget in (None, 1600):
                    with self.subTest(dtype=dtype, overflow=overflow, budget=budget):
                        torch.manual_seed(11)
                        # head_dim=16 (64 // 4) matches Triton tl.dot minimum K=16 for packed_kernels.
                        cfg = Qwen2_5_VLConfig(
                            text_config=dict(vocab_size=64, hidden_size=64, intermediate_size=96,
                                num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                                eos_token_id=63, max_position_embeddings=64 if overflow else 4096,
                                rope_parameters=dict(rope_type='default', rope_theta=1000000., mrope_section=[2, 3, 3])),
                            vision_config=dict(depth=2, hidden_size=16, intermediate_size=32, num_heads=2,
                                patch_size=2, spatial_merge_size=2, temporal_patch_size=2, window_size=8,
                                out_hidden_size=64, fullatt_block_indexes=[1]),
                            image_token_id=60, video_token_id=61, vision_start_token_id=58, vision_end_token_id=59)
                        model = Qwen2_5_VLForConditionalGeneration(cfg).to(device='cuda:0', dtype=dtype).eval()
                        proc = processor()
                        config = StreamingConfig(model_family='qwen2_5_vl', device='cuda:0',
                            budget_tokens=1600, recent_frames=1, topk=2, group_size=8,
                            scoring_strategy='frame_mean_query', scoring_scope='frame',
                            frame_score_batch_size=1, compression_granularity='head',
                            max_new_tokens=2)
                        engine = Qwen2_5_VLEngine(asdict(config), model=model, processor=proc)
                        timestamps = (0.0, 2.0, 50.0, 52.0, 100.0, 102.0) if overflow else (0.0, 2.0, 4.0, 6.0, 8.0, 10.0)
                        for idx, ts in enumerate(timestamps):
                            engine.append_frame(frames[idx].numpy(), ts)
                        engine.close_segment()
                        # Trigger quantization so packed/ragged/dense all exercise low-bit M-RoPE materialization.
                        engine.cache.budget = max(engine.cache.persistent_bytes() // 2, 1)
                        try:
                            engine.cache._enforce_budget()
                        except MemoryError:
                            pass

                        snapshot = engine.cache.acquire_snapshot(1)
                        q_ids = engine._question_ids('what?').to('cuda:0')
                        p_ids = engine._question_ids(engine.tokenizer.texts[-1] if False else '<|vision_end|>\nwhat?<|im_end|>\n<|im_start|>assistant\n').to('cuda:0')
                        max_pos = engine.decoder.config.max_position_embeddings
                        reserved = max(q_ids.shape[-1], p_ids.shape[-1]) + 2

                        def run_qa(mode):
                            from model.suprkv.attention import RetrieveLayer
                            hits = set()
                            contexts = [RetrieveLayer(snapshot, layer, 2, hits,
                                                      budget_tokens=budget,
                                                      max_position_embeddings=max_pos,
                                                      qa_reserved_tokens=reserved)
                                        for layer in range(len(engine.decoder.layers))]
                            if mode == 'ragged':
                                ctx = patch('model.suprkv.attention.ragged_supported', return_value=True)
                                pack_flag = False
                            elif mode == 'packed':
                                ctx = patch('model.suprkv.attention.ragged_supported', return_value=False)
                                pack_flag = True
                            else:
                                ctx = patch('model.suprkv.attention.ragged_supported', return_value=False)
                                pack_flag = False
                            # Temporarily re-patch packed_attention flag on layer forward via separate closure check.
                            if pack_flag:
                                from model.suprkv.attention import streaming_attention_forward
                                from model.rekv.patch import huggingface_forward
                                old_fwds = [l.self_attn.forward for l in engine.decoder.layers]
                                packed_fwd = huggingface_forward(streaming_attention_forward(
                                    engine.decoder.layers[0].self_attn._streaming_n_local,
                                    engine.sink_tokens, fattn=True, packed_attention=True))
                                for l in engine.decoder.layers:
                                    l.self_attn.forward = packed_fwd.__get__(l.self_attn, type(l.self_attn))
                            try:
                                with ctx:
                                    ret = engine.decoder(input_ids=q_ids, past_key_values=contexts, use_cache=True, return_dict=True)
                                    out = engine.decoder(input_ids=p_ids, past_key_values=ret.past_key_values, use_cache=True, return_dict=True)
                                    step1 = engine.decoder(input_ids=torch.tensor([[4]], device='cuda:0'),
                                                           past_key_values=out.past_key_values, use_cache=True, return_dict=True)
                                    return out.last_hidden_state, step1.last_hidden_state, hits
                            finally:
                                if pack_flag:
                                    for l, fwd in zip(engine.decoder.layers, old_fwds):
                                        l.self_attn.forward = fwd

                        engine._set_window('qa', max_new_tokens=2, qa_prefix_tokens=4096)
                        dense_h0, dense_h1, dense_hits = run_qa('dense')
                        ragged_h0, ragged_h1, ragged_hits = run_qa('ragged')
                        packed_h0, packed_h1, packed_hits = run_qa('packed')
                        engine.cache.release_snapshot(1)
                        self.assertEqual(dense_hits, ragged_hits)
                        self.assertEqual(dense_hits, packed_hits)
                        tol = dict(atol=2e-2, rtol=2e-2) if dtype == torch.bfloat16 else dict(atol=5e-3, rtol=5e-3)
                        torch.testing.assert_close(ragged_h0, dense_h0, **tol)
                        torch.testing.assert_close(ragged_h1, dense_h1, **tol)
                        torch.testing.assert_close(packed_h0, dense_h0, **tol)
                        torch.testing.assert_close(packed_h1, dense_h1, **tol)

    def test_cli_routes_presets_and_custom_paths_to_both_backbones(self):
        for name in (name for name in MODEL_PATHS if model_family(name) == 'qwen2_5_vl'):
            for method in ('rekv', 'suprkv'):
                args = run_eval.build_parser().parse_args([
                    '--method', method, '--model', name, '--dataset', 'rvs_ego',
                    '--model_path', '/local/qwen'])
                if method == 'suprkv':
                    config = make_config(args)
                    self.assertEqual(config.model_family, 'qwen2_5_vl')
                    self.assertEqual(config.model_path, '/local/qwen')
                else:
                    with patch('video_qa.methods.rekv.import_module') as imported:
                        ReKVMethod().load(args)
                    imported.assert_called_once_with('model.rekv.qwen2_5_vl_rekv')
                    self.assertEqual(imported.return_value.load_model.call_args.kwargs['model_path'], '/local/qwen')
                    self.assertIn('--model_path', ReKVMethod().worker_arguments(args))
        args = base.build_parser('rekv').parse_args([
            '--model', 'qwen2_5_vl_7b', '--n_local', '100',
            '--anno_path', 'unused', '--save_dir', 'unused'])
        with self.assertRaisesRegex(ValueError, 'n_local >= 196'):
            ReKVMethod().validate(args)

    @torch.inference_mode()
    def test_mrope_history_probabilities_compacts_with_topk_and_reserved_tokens(self):
        from model.suprkv.cache import StreamingKVCache
        model = Qwen2_5_VLForConditionalGeneration(tiny_config()).eval()
        decoder = model.model.language_model
        rope = SimpleNamespace(inv_freq=decoder.rotary_emb.inv_freq.clone(),
                               distance_scale=1.0, mrope_section=(1, 1, 2))
        sink_len = 3
        sink_k = rotate_at(torch.randn(2, sink_len, 8), torch.arange(sink_len), rope)
        sink_v = torch.zeros_like(sink_k)
        cache = StreamingKVCache([(sink_k, sink_v)], 10**9, None, recent_frames=1,
                                 group_size=8, dtype=torch.float32,
                                 compression_granularity='head', position_bias=rope)
        # 3D M-RoPE must preserve post-RoPE representatives (do NOT enable 1D pre-RoPE mode).
        self.assertIsNone(cache._prerope_bias)
        # 40 frames with huge timestamps exceeding max_position_embeddings=32; topk=4, reserved=10.
        for f in range(40):
            t_pos = sink_len + 20 * f
            pos_3d = build_video_mrope_positions(t_pos, 4, 4, sink_len, 'cpu')
            raw = torch.randn(2, 16, 8)
            post = rotate_at_3d(raw, pos_3d, rope)
            cache.append_frame(float(f), [(post, torch.zeros_like(post))], rope_start=t_pos, grid_hw=(4, 4))
            self.assertFalse(cache.frames[f].layers[0].representative_is_prerope)
        snapshot = cache.acquire_snapshot(1)
        # Actual QA only holds topk=4 frames, so compacted qa_start is max(sink_len+4-1, sink_len+4-1)+1 = 7.
        _, qa_actual = snapshot._mrope_layout(
            sink_len, snapshot.frames[:4], max_position_embeddings=32, reserved_tokens=10)
        _, qa_est = snapshot._mrope_layout(
            sink_len, snapshot.frames, max_position_embeddings=32, reserved_tokens=10, max_frames=4)
        self.assertEqual(qa_est, qa_actual)
        self.assertLessEqual(qa_est + 10, 32)
        # Verify history_probabilities matches an independent reference at qa_est (not overflowing to 40+3).
        q = torch.randn(1, 4, 2, 8)
        qk = torch.randn(1, 2, 2, 8)
        avail, probs, _ = snapshot.history_probabilities(
            0, q, rope, question_key=qk, max_position_embeddings=32, topk=4, qa_reserved_tokens=10)
        self.assertEqual(len(avail), 39)
        q_rot = rotate_at(q, torch.arange(qa_est, qa_est + 2), rope)
        qk_rot = rotate_at(qk, torch.arange(qa_est, qa_est + 2), rope)
        frames = list(snapshot.frames)
        reps = torch.stack([f.layers[0].representative for f in frames])
        delta_t = torch.tensor([(qa_est - 1) - f.rope_start for f in frames], dtype=torch.int64)
        reps_rot = rotate_temporal_delta(reps, delta_t[:, None], rope)
        ref_probs = []
        for h in range(2):
            keys_h = torch.cat([reps_rot[:, h], sink_k[h], qk_rot[0, h]], dim=0)
            scores_h = (q_rot[0, 2*h:2*h+2] @ keys_h.T) / (8 ** 0.5)
            scores_h[..., :40] += float(torch.tensor(16.0).log())
            scores_h[..., -2:].masked_fill_(torch.triu(torch.ones((2, 2), dtype=torch.bool), diagonal=1), float('-inf'))
            ref_probs.append(scores_h.softmax(-1)[..., :39].mean((0, 1)))
        torch.testing.assert_close(probs, torch.stack(ref_probs), rtol=1e-5, atol=1e-5)

    @unittest.skipUnless(torch.cuda.is_available(), 'ReKV ContextManager requires CUDA')
    @torch.inference_mode()
    def test_rekv_real_cache_encode_retrieve_and_resume(self):
        model = Qwen2_5_VL_ReKV(tiny_config(), processor=processor(), n_frame_tokens=196,
            init_prompt_ids=[1, 2, 3], n_local=392, topk=1, chunk_size=1).cuda().eval()
        patch_hf(model.language_model, n_init=3, n_local=392, topk=1, chunk_size=1,
                 block_size=196, max_cached_block=4, exc_block_size=196, fattn=False,
                 async_global_stream=False)
        model.encode_init_prompt()
        model.encode_video(self.frames)
        prompt = dict(question='what?', prompt=model.get_prompt('what?'))
        for indices in (None, [[0]]):
            answer = model.question_answering(prompt, max_new_tokens=2, retrieved_indices=indices)
            self.assertEqual(answer, 'a person walks')
        model.encode_video(self.frames[:1])
        self.assertTrue(all(cache.length == 3 + 4 * 196 for cache in model.kv_cache))

    @torch.inference_mode()
    def test_suprkv_qwen2_5_vl_high_fps_t_pos_strictly_monotonic(self):
        frames = torch.randint(0, 256, (6, 16, 24, 3), dtype=torch.uint8)
        config = StreamingConfig(model_family='qwen2_5_vl', device='cpu',
            budget_tokens=4000, recent_frames=1, topk=4, group_size=8,
            scoring_strategy='frame_mean_query', scoring_scope='frame',
            frame_score_batch_size=1, compression_granularity='head', max_new_tokens=2)
        model = Qwen2_5_VLForConditionalGeneration(tiny_config()).eval()
        proc = processor()
        engine = Qwen2_5_VLEngine(asdict(config), model=model, processor=proc)
        # Timestamps spaced by 0.1s (< 1/tokens_per_second = 0.5s) would collide on int(t * 2) == 0 without guard.
        for i in range(6):
            engine.append_frame(frames[i].numpy(), float(i) * 0.1)
            if i == 2:
                # Odd-frame flush mid-stream must also preserve strict t_pos monotonicity.
                engine.flush_pending_frames()
        engine.flush_pending_frames()
        t_positions = [f.rope_start for f in engine.cache.frames.values()]
        self.assertGreaterEqual(len(t_positions), 3)
        self.assertTrue(all(b > a for a, b in zip(t_positions, t_positions[1:])),
                        f'Expected strictly increasing t_pos, got {t_positions}')
        engine.reset()
        self.assertIsNone(engine._last_t_pos)

    @torch.inference_mode()
    def test_suprkv_qwen2_5_vl_caps_high_res_patch_tokens_and_runs_default_ib_mode(self):
        # Simulate checkpoint's whole-video max_pixels (huge longest_edge) on a high-res clip.
        # Tiny vision_config has patch_size=2, spatial_merge_size=2 -> factor=4 (16 px/token).
        # With qwen_max_patch_tokens=16 -> cap=256 px; a 40x64 frame (2560 px = 160 tokens uncapped)
        # must be downscaled to <=16 tokens/patch while preserving aspect ratio and fitting a tight budget.
        model = Qwen2_5_VLForConditionalGeneration(tiny_config()).eval()
        high_cap_proc = SimpleNamespace(
            tokenizer=Tokenizer(),
            video_processor=Qwen2VLVideoProcessor(
                patch_size=2, temporal_patch_size=2, merge_size=2,
                size=dict(shortest_edge=16, longest_edge=12_845_056),
            ),
        )
        config = StreamingConfig(
            model_family='qwen2_5_vl', device='cpu',
            budget_tokens=1200, recent_frames=2, topk=4, group_size=8,
            scoring_strategy='frame_info_nucleus', scoring_scope='frame',
            rate_policy='info_bottleneck', compression_granularity='head',
            max_new_tokens=2,
        )
        raw_cfg = asdict(config)
        raw_cfg['qwen_max_patch_tokens'] = 16
        engine = Qwen2_5_VLEngine(raw_cfg, model=model, processor=high_cap_proc)
        self.assertEqual(engine._video_processor_size, {'shortest_edge': 16, 'longest_edge': 256})

        frames = torch.randint(0, 256, (5, 40, 64, 3), dtype=torch.uint8)
        # Without the cap, the same 40x64 clip produces 160 tokens/patch (exceeding the cap 10x).
        uncapped_cfg = asdict(config)
        uncapped_cfg['qwen_max_patch_tokens'] = None
        uncapped_engine = Qwen2_5_VLEngine(uncapped_cfg, model=model, processor=high_cap_proc)
        self.assertIsNone(uncapped_engine._video_processor_size)
        _, _, uncapped_hw = uncapped_engine._encode_clip_features([frames[0], frames[1]])
        self.assertEqual(uncapped_hw[0] * uncapped_hw[1], 160)

        with StreamingRuntime(config, lambda _: engine) as runtime:
            for idx in range(5):
                runtime.append_frame(frames[idx].numpy(), float(idx * 2))
            ans = runtime.ask('what happens?')
            self.assertEqual(ans['answer'], 'a person walks')
            self.assertEqual(engine.cache.next_id, 3)
            for frame in engine.cache.frames.values():
                self.assertLessEqual(frame.token_count, 16)
                self.assertLess(frame.grid_hw[0], frame.grid_hw[1])
            self.assertLessEqual(engine.cache.persistent_bytes(), engine.cache.budget)

        # When processor longest_edge is already tighter than the cap, leave processor defaults untouched.
        tight_engine = Qwen2_5_VLEngine(asdict(config), model=model, processor=processor())
        self.assertIsNone(tight_engine._video_processor_size)


if __name__ == '__main__':
    unittest.main()
