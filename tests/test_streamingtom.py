"""StreamingTOM CPU regressions and tensor comparisons with the supplied upstream checkout."""
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from transformers import LlavaOnevisionConfig, LlavaOnevisionForConditionalGeneration, Qwen2Config

from model.streamingtom.config import StreamingTOMConfig
from model.streamingtom.ctr import CTR
from model.streamingtom.oqm import LayerMemory
from model.streamingtom.runtime import POST_QUESTION, StreamingTOMRuntime, sample_token
from model.streamingtom.vision import attention_with_importance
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

    def test_partial_batches_repeated_queries_and_video_reset(self):
        config = LlavaOnevisionConfig(
            text_config=Qwen2Config(vocab_size=151648, hidden_size=16, intermediate_size=32,
                                    num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2),
            vision_config=dict(model_type='siglip_vision_model', image_size=27, patch_size=1,
                               hidden_size=8, intermediate_size=12, num_hidden_layers=2, num_attention_heads=2))
        tokenizer = Tokenizer()
        model = LlavaOnevisionForConditionalGeneration(config)
        runtime = StreamingTOMRuntime(model, SimpleNamespace(tokenizer=tokenizer),
            StreamingTOMConfig(streaming_encoder_batch_size=2, oqm_sliding_window_size=50,
                               oqm_retrieval_max_tokens=1))
        frame = np.random.default_rng(42).integers(0, 256, (27, 27, 3), dtype=np.uint8)
        query = {'prompt': runtime.get_prompt('which?')}
        runtime.question_answering(query, max_new_tokens=1)
        self.assertFalse(runtime.memory[0].blocks)
        runtime.append_frame(frame, 0)
        first = runtime.question_answering(query, max_new_tokens=2)
        self.assertEqual(runtime.question_answering(query, max_new_tokens=2), first)
        self.assertEqual(tokenizer.prompts[-2:], ['which?', 'which?' + POST_QUESTION])
        runtime.append_frame(frame, 1)
        runtime.append_frame(frame, 2)
        for memory in runtime.memory:
            self.assertEqual(sum(len(block.group_keys) for block in memory.blocks), 3)
            self.assertEqual(memory.window()[0].size(2), 14 + 50)
        runtime.question_answering(query, max_new_tokens=2)
        runtime.reset()
        self.assertFalse(runtime.pending or runtime.ctr_state or runtime.memory)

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
