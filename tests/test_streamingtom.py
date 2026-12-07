"""StreamingTOM CPU regressions and tensor comparisons with the supplied upstream checkout."""
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from transformers import LlavaOnevisionConfig, LlavaOnevisionForConditionalGeneration, Qwen2Config

from model.streamingtom.budget import CacheBudget
from model.streamingtom.config import StreamingTOMConfig
from model.streamingtom.ctr import CTR
from model.streamingtom.oqm import LayerMemory, MemoryBlock
from model.streamingtom.runtime import POST_QUESTION, StreamingTOMRuntime, sample_token
from model.streamingtom.vision import attention_with_importance
from model.suprkv.cache import StreamingKVCache, footprint
from video_qa import run_eval
from video_qa.methods import get_method, validate_arguments
from video_qa.streamingtom_offline_vqa import StreamingTOMOfflineVQA


class Tokenizer:
    eos_token_id = 151645

    def __init__(self):
        self.prompts = []

    def __call__(self, text, **kwargs):
        self.prompts.append(text)
        return SimpleNamespace(input_ids=torch.tensor([[10, 11, len(text)]]))

    def decode(self, tokens, **kwargs):
        return str(tokens)


def cache_footprint(layers, histories):
    # Independent full traversal of the persistent objects, including shared views.
    seen, storages = set(), set()
    roots = [layers, *(layer.prefix for layer in layers), *histories]
    return sum(footprint(root, seen, storages) for root in roots)


def frame_blocks(layers, start, count):
    blocks = []
    for index, layer in enumerate(layers):
        key = layer.prefix[0]
        heads, dim = key.size(1), key.size(-1)
        ids = torch.arange(start, start + count, device=key.device, dtype=key.dtype) + 100 * index
        raw = ids[:, None].repeat(1, heads * dim)
        keys = ids.repeat_interleave(layer.config.oqm_group_size)[None, None, :, None].expand(1, heads, -1, dim)
        blocks.append(layer.encode_block(raw, keys, -keys))
    return blocks


class StreamingTOMTests(unittest.TestCase):
    def setUp(self):
        self.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, self.threads)
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.manual_seed(42)

    def test_launcher_worker_roundtrip(self):
        from video_qa.base import build_parser
        method = get_method('streamingtom')
        args = run_eval.build_parser().parse_args(['--method', method.name, '--dataset', 'egoschema',
            '--oqm-enable-quantization', 'false', '--streamingtom-use-full-prompt', '1'])
        validate_arguments(args, method)
        self.assertEqual(args.sample_fps, 'auto')
        worker = build_parser(method.name).parse_args([
            '--save_dir', 'unused', '--anno_path', 'unused', *method.worker_arguments(args)])
        self.assertEqual(method.config(args), method.config(worker))
        self.assertFalse(method.config(worker).oqm_enable_quantization)
        self.assertTrue(method.config(worker).streamingtom_use_full_prompt)
        original_dir = method.result_dir(args, 'egoschema')
        self.assertNotIn('cache_size', method.analyzer_kwargs(args)['record_metadata'])
        for flag, value in (('--cache_size', 4096), ('--cache-size', 8192)):
            args = run_eval.build_parser().parse_args(['--method', method.name, '--dataset', 'egoschema',
                '--oqm-enable-quantization', 'false', '--streamingtom-use-full-prompt', '1', flag, str(value)])
            validate_arguments(args, method)
            worker = build_parser(method.name).parse_args([
                '--save_dir', 'unused', '--anno_path', 'unused', *method.worker_arguments(args)])
            self.assertEqual(method.config(worker).cache_size, value)
            self.assertEqual(method.analyzer_kwargs(worker)['record_metadata']['cache_size'], value)
            self.assertEqual(method.result_dir(args, 'egoschema'), original_dir.replace('/fps_', f'_cache{value}/fps_'))
        for invalid in (0, -1, 1.5, True):
            with self.assertRaisesRegex(ValueError, 'cache_size'):
                StreamingTOMConfig(cache_size=invalid)
        with self.assertRaises(ValueError):
            StreamingTOMConfig(ctr_retain_tokens=49)
        with self.assertRaises(ValueError):
            StreamingTOMConfig(oqm_quantization_bits=2)  # 50 cannot pack four 2-bit tokens per byte.

    def test_offline_sampling_duration_boundary_and_short_clip(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'video.npy'
            sample = dict(video_path=str(path), conversations=[{'question': 'q'}])
            worker = StreamingTOMOfflineVQA([sample], tmp, 'auto', None)
            for length, expected in [(1, 1), (1800, 900), (1801, 361)]:
                np.save(path, np.arange(length))
                times = [time for time, _ in worker.frame_source(sample)]
                self.assertEqual(len(times), expected)
                self.assertEqual((times[0], times[-1]), (0, length-1))

    def test_vision_saliency_is_mean_incoming_attention(self):
        from transformers.models.siglip.modeling_siglip import SiglipAttention, SiglipVisionConfig
        attention = SiglipAttention(SiglipVisionConfig(hidden_size=24, num_attention_heads=3))
        x = torch.randn(2, 71, 24)
        q, k, v = [proj(x).reshape(2, 71, 3, 8).transpose(1, 2)
                   for proj in (attention.q_proj, attention.k_proj, attention.v_proj)]
        probs = ((q @ k.transpose(-1, -2)) * attention.scale).softmax(-1)
        output, scores = attention_with_importance(attention, x)
        torch.testing.assert_close(scores, probs.mean((1, 2)))
        torch.testing.assert_close(output, attention.out_proj((probs @ v).transpose(1, 2).reshape_as(x)))

    def tiny_runtime(self, settings):
        config = LlavaOnevisionConfig(
            text_config=Qwen2Config(vocab_size=151648, hidden_size=16, intermediate_size=32,
                                    num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2),
            vision_config=dict(model_type='siglip_vision_model', image_size=27, patch_size=1,
                               hidden_size=8, intermediate_size=12, num_hidden_layers=2, num_attention_heads=2))
        tokenizer = Tokenizer()
        model = LlavaOnevisionForConditionalGeneration(config)
        return StreamingTOMRuntime(model, SimpleNamespace(tokenizer=tokenizer), settings)

    def test_partial_batches_repeated_queries_and_video_reset(self):
        runtime = self.tiny_runtime(StreamingTOMConfig(streaming_encoder_batch_size=2,
                                    oqm_sliding_window_size=50, oqm_retrieval_max_tokens=1))
        frame = np.random.default_rng(42).integers(0, 256, (27, 27, 3), dtype=np.uint8)
        query = {'prompt': runtime.get_prompt('which?')}
        runtime.question_answering(query, max_new_tokens=1)
        self.assertFalse(runtime.memory[0].blocks)
        runtime.append_frame(frame, 0)
        first = runtime.question_answering(query, max_new_tokens=2)
        self.assertEqual(runtime.question_answering(query, max_new_tokens=2), first)
        self.assertEqual(runtime.tokenizer.prompts[-2:], ['which?', 'which?' + POST_QUESTION])
        runtime.append_frame(frame, 1)
        runtime.append_frame(frame, 2)
        for memory in runtime.memory:
            self.assertEqual(sum(len(block.group_keys) for block in memory.blocks), 3)
            self.assertEqual(memory.window()[0].size(2), 14 + 50)
        runtime.question_answering(query, max_new_tokens=2)
        runtime.reset()
        self.assertFalse(runtime.pending or runtime.ctr_state or runtime.memory)

    def test_cache_budget_matches_suprkv_and_evicts_complete_frames(self):
        for device in ['cpu'] + (['cuda'] if torch.cuda.is_available() else []):
            for bits, quantized in ((2, True), (4, True), (4, False)):
                with self.subTest(bits=bits, quantized=quantized, device=device):
                    settings = StreamingTOMConfig(ctr_retain_tokens=8, oqm_group_size=8,
                        oqm_quantization_bits=bits, oqm_enable_quantization=quantized, cache_size=8192)
                    layers = []
                    for heads in (1, 2):
                        kv = torch.zeros(2, 1, heads, 14, 128, device=device, dtype=torch.float16)
                        layers.append(LayerMemory(settings, tuple(kv.unbind())))  # K/V share storage.
                    sink = [(k[0], v[0]) for k, v in (layer.prefix for layer in layers)]
                    self.assertEqual(CacheBudget(layers, 8192).budget_bytes, StreamingKVCache(sink, 8192, 8).budget)
                    unit = 4 * (1 + 2) * 128
                    minimum = cache_footprint(layers, [(b,) for b in frame_blocks(layers, 0, 1)]) // unit + 1
                    with self.assertRaisesRegex(ValueError, f'at least {minimum} '):
                        CacheBudget(layers, minimum - 1)
                    budget = CacheBudget(layers, minimum)
                    for start, count in ((0, 5), (5, 1), (6, 4)):
                        budget.commit(frame_blocks(layers, start, count))
                        used = cache_footprint(layers, [layer.blocks for layer in layers])
                        self.assertEqual(budget.ledger.total, used)
                        self.assertLess(used, minimum * unit)
                        for index, layer in enumerate(layers):
                            self.assertEqual(len(layer.blocks), 1)
                            block = layer.blocks[0]
                            last_id = 100 * index + start + count - 1
                            self.assertEqual(block.group_keys[:, 0].tolist(), [last_id])
                            for t in (block.group_keys, *block.kv):
                                self.assertEqual(t.untyped_storage().nbytes(), t.numel() * t.element_size())
                            query = layer.prefix[0].new_ones(1, 2 * layer.prefix[0].size(1), 1, 128)
                            kv = layer.retrieve(layer.select(query))
                            torch.testing.assert_close(layer.window(), kv)
                            self.assertEqual(kv[0][0, 0, 14:, 0].tolist(), [last_id] * 8)
                            self.assertEqual(kv[1][0, 0, 14:, 0].tolist(), [-last_id] * 8)

    def test_exact_budget_boundary_and_failed_compaction(self):
        settings = StreamingTOMConfig(ctr_retain_tokens=8, oqm_group_size=8,
                                      oqm_enable_quantization=False, cache_size=8192)
        layer = LayerMemory(settings, tuple(torch.zeros(1, 1, 14, 1) for _ in range(2)))
        layers = [layer]
        first, second = frame_blocks(layers, 0, 4)[0], frame_blocks(layers, 4, 2)[0]
        exact = cache_footprint(layers, [(first, second)])
        self.assertEqual(exact % 4, 0)
        budget = CacheBudget(layers, exact // 4)
        budget.commit([first])
        before = budget.ledger.total
        with patch.object(MemoryBlock, 'keep_suffix', side_effect=RuntimeError('allocation failed')):
            with self.assertRaisesRegex(RuntimeError, 'allocation failed'):
                budget.commit([second])
        self.assertEqual(budget.ledger.total, before)
        self.assertIs(layer.blocks[0], first)
        budget.commit([second])
        self.assertEqual([b.group_keys[:, 0].tolist() for b in layer.blocks], [[1, 2, 3], [4, 5]])
        self.assertEqual(budget.ledger.total, cache_footprint(layers, [layer.blocks]))
        self.assertLess(budget.ledger.total, exact)

    def test_bounded_runtime_can_answer_and_reset(self):
        settings = StreamingTOMConfig(streaming_encoder_batch_size=3, cache_size=1)
        runtime = self.tiny_runtime(settings)
        frame = np.zeros((27, 27, 3), dtype=np.uint8)
        runtime.append_frame(frame, 0)
        with self.assertRaisesRegex(ValueError, r'at least (\d+) ') as caught:
            runtime.flush()
        minimum = int(str(caught.exception).split('at least ')[1].split()[0])
        runtime = self.tiny_runtime(replace(settings, cache_size=minimum))
        for i in range(4):
            runtime.append_frame(frame, i)
        query = {'prompt': 'which?'}
        answer = runtime.question_answering(query, max_new_tokens=2)
        self.assertEqual(runtime.question_answering(query, max_new_tokens=2), answer)
        self.assertTrue(all(sum(len(b.group_keys) for b in layer.blocks) == 1 for layer in runtime.memory))
        runtime.reset()
        self.assertIsNone(runtime.cache_budget)
        self.assertFalse(runtime.memory or runtime.pending or runtime.ctr_state)
        runtime.question_answering(query, max_new_tokens=1)
        self.assertTrue(all(not layer.blocks for layer in runtime.memory))

    @unittest.skipUnless((Path(__file__).resolve().parents[1] / 'StreamingTOM/streamingtom/core.py').exists(),
                         'requires the upstream StreamingTOM checkout')
    def test_reference_ctr_and_oqm(self):
        from StreamingTOM.streamingtom.modules import ctr, oqm
        from StreamingTOM.streamingtom.modules.attention_processor import StreamingTOMAttentionProcessor
        from StreamingTOM.streamingtom.tasks.query import QueryTask

        # Include static, dynamic and mixed patches on both sides of a batch boundary.
        features = torch.randn(4, 196, 16)
        features[1, ::2] = features[0, ::2]
        features[2] = features[1]
        scores = torch.rand(4, 196)
        config = StreamingTOMConfig()
        with patch.object(ctr, 'get_streamingtom_config', return_value=SimpleNamespace(config=asdict(config))):
            reference_ctr = ctr.CTR()
        for implementation in (reference_ctr, CTR(config)):
            torch.manual_seed(10)
            state = {}
            result = []
            for batch in (slice(0, 2), slice(2, 4)):
                tokens, state = implementation.compress_features(features[batch], state, scores[batch])
                result.append(tokens)
            if implementation is reference_ctr:
                expected = torch.cat(result)
            else:
                torch.testing.assert_close(torch.cat(result), expected, rtol=0, atol=0)

        prefix = (torch.randn(1, 2, 14, 8), torch.randn(1, 2, 14, 8))
        for bits, enabled in ((2, True), (4, True), (4, False)):
            with self.subTest(bits=bits, enabled=enabled):
                config = StreamingTOMConfig(ctr_retain_tokens=8, oqm_group_size=8, oqm_quantization_bits=bits,
                    oqm_sliding_window_size=24, oqm_retrieval_max_tokens=9, oqm_enable_quantization=enabled)
                memory = LayerMemory(config, prefix)
                with patch.object(oqm, 'get_streamingtom_config', return_value=SimpleNamespace(config=asdict(config))):
                    reference = oqm.OQM()
                reference.store_system_prompt('video', 0, *prefix)
                for count in (3, 2):
                    raw = torch.randn(count * 8, 16)
                    kv = [torch.randn(1, 2, count * 8, 8) for _ in range(2)]
                    memory.blocks.append(memory.encode_block(raw.view(count, 8, -1).mean(1), *kv))
                    reference.store_token_keys_as_groups('video', 0, raw)
                    reference.store_kv_cache('video', 0, *kv)
                    torch.testing.assert_close(memory.window(), reference.get_windowed_kv('video', 0), atol=0, rtol=0)
                ctx = SimpleNamespace(video_id='video', retrieval_info={'budget': 9},
                                      _encode_num_heads_kv=2, selected_vision_group_indices_per_layer={})
                query = torch.randn(1, 4, 7, 8)
                source_kv = StreamingTOMAttentionProcessor(ctx, reference)._retrieve_mode(0, query)
                indices = memory.select(query)
                self.assertEqual(len(indices), 2)  # ceil(9 / 8)
                torch.testing.assert_close(indices, ctx.selected_vision_group_indices_per_layer[0])
                torch.testing.assert_close(memory.retrieve(indices), source_kv, atol=0, rtol=0)
                for boundary in ([0, 3], [2, 4]):
                    idx = torch.tensor(boundary)
                    torch.testing.assert_close(memory.retrieve(idx), reference.get_selective_kv('video', 0, idx),
                                               rtol=0, atol=0)

        logits = torch.randn(128)
        sampler = QueryTask(None, {})._sample_token
        for sampling in (False, True):
            params = dict(do_sample=sampling, temperature=0.7, top_k=32, top_p=0.8)
            torch.manual_seed(42)
            expected = sampler(logits, **params)
            torch.manual_seed(42)
            self.assertEqual(sample_token(logits, **params), expected)


if __name__ == '__main__':
    unittest.main()
