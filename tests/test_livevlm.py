"""LiveVLM cache differential tests and clip-to-answer integration tests."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np
import torch
from transformers import LlavaOnevisionConfig, LlavaOnevisionForConditionalGeneration, Qwen2Config

from model.livevlm.cache import compress, retrieve
from model.livevlm.config import LiveVLMConfig
from model.livevlm.runtime import LiveVLMRuntime, RotaryTable, live_attention, select_frames
from video_qa import run_eval
from video_qa.base import build_parser
from video_qa.livevlm_stream_vqa import LiveVLMStreamVQA
from video_qa.livevlm_vqa import frame_source
from video_qa.methods import get_method, validate_arguments


UPSTREAM = Path(__file__).resolve().parents[1] / 'LiveVLM/modules/cache_utils.py'


class Tokenizer:
    eos_token_id = -1

    def __call__(self, text, **kwargs):
        return SimpleNamespace(input_ids=torch.tensor([[ord(c) % 64 for c in text]]))

    def decode(self, ids, **kwargs):
        return str(ids)


class LiveVLMTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.set_num_threads(1)
        torch.manual_seed(42)

    @unittest.skipUnless(UPSTREAM.exists(), 'requires the supplied LiveVLM checkout')
    def test_source_compression_and_retrieval(self):
        from LiveVLM.modules.cache_utils import StreamCache

        for dtype in (torch.float32, torch.float16):
            kv = tuple(torch.randn(1, 3, 321, 8, dtype=dtype) for _ in range(2))
            query = torch.randn(1, 12, 43, 8, dtype=dtype)
            for recent in (0, 1):
                for scatter in (0., 0.1, 0.5, 1.):
                    config = LiveVLMConfig(cache_size=80 + recent * 196, recent_frames=recent,
                                           chunk_size=9, scatter_ratio=scatter)
                    ref = StreamCache()
                    ref.initialize(config.cache_size, recent, scatter, config.chunk_size)
                    prefix = 7
                    kwargs = dict(prefix_len=prefix, query_states=query)
                    expected = ref.cache_compression_diversity(*kv, 0, kwargs)
                    actual = compress(kv, query, prefix, config)
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    for ratio in (0., .4, .999, 1.):
                        # Use the original first-answer update with an empty suffix to
                        # inspect the selected KV alone, including the incomplete chunk.
                        ref.key_cache, ref.value_cache = [expected[0]], [expected[1]]
                        ref.observation_len = 11
                        ref.tmp_key_cache, ref.tmp_value_cache = [], []
                        opts = dict(kwargs, sparse=f'no-{scatter}-{ratio}')
                        selected = ref.query_retrieval(*(t[:, :, :0] for t in kv), 0, opts)
                        actual = retrieve(expected, query, 11, prefix, replace(config, retr_ratio=ratio))
                        torch.testing.assert_close(actual, selected, rtol=0, atol=0)

    def test_clip_filter_compares_adjacent_input_frames(self):
        angle = torch.deg2rad(torch.tensor([0., 30., 60., 120.]))
        frames = torch.stack((angle.cos(), angle.sin()), dim=-1)[:, None].expand(-1, 196, -1)
        torch.testing.assert_close(select_frames(frames), frames[[0, 3]])
        torch.testing.assert_close(select_frames(frames[2:3]), frames[2:3])

    def test_attention_reindexes_history_and_masks_from_the_right(self):
        length, head_dim = 13, 8
        cfg = Qwen2Config(max_position_embeddings=12)
        rotary = RotaryTable(cfg, head_dim, torch.device('cpu'), torch.float32)
        keys, values = (torch.randn(1, 2, length, head_dim) for _ in range(2))
        freq = cfg.rope_parameters['rope_theta'] ** (-torch.arange(0, head_dim, 2).float() / head_dim)
        angles = torch.outer(torch.arange(length).float(), freq).repeat(1, 2)

        def rotate(x, positions):
            left, right = x.chunk(2, dim=-1)
            return x * angles[positions].cos() + torch.cat((-right, left), dim=-1) * angles[positions].sin()

        for count in (1, 5, length):
            query = torch.randn(1, 4, count, head_dim)
            q_pos = torch.arange(length - count, length)
            k_pos = torch.arange(length)
            q = rotate(query, q_pos)
            k = rotate(keys, k_pos).repeat_interleave(2, dim=1)
            scores = (q @ k.transpose(-2, -1)) / head_dim**0.5
            scores.masked_fill_(k_pos > q_pos[:, None], -torch.inf)
            expected = scores.softmax(-1) @ values.repeat_interleave(2, dim=1)
            torch.testing.assert_close(live_attention(query, keys, values, rotary, 2),
                                       expected.transpose(1, 2))

    def test_streaming_sampling_and_launcher_profile(self):
        method = get_method('livevlm')
        args = run_eval.build_parser().parse_args(['--method', 'livevlm', '--dataset', 'mlvu',
                                                   '--scatter-ratio', '0', '--retr_ratio', '1'])
        validate_arguments(args, method)
        self.assertEqual(args.sample_fps, .5)
        worker = build_parser('livevlm').parse_args([
            '--anno_path', 'unused', '--save_dir', 'unused', *method.worker_arguments(args)])
        self.assertEqual(method.config(args), method.config(worker))
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'video.npy'
            for length, expected_rate, stride in ((1800, .5, 2), (1801, .2, 5)):
                np.save(path, np.arange(length))
                frames, rate = frame_source(path, .5)
                self.assertEqual(rate, expected_rate)
                self.assertEqual([int(frame) for _, frame in frames], list(range(0, length, stride)))
            # For a long video, 10s exposes two samples. A repeated cutoff adds no frames.
            model = Mock()
            model.question_answering.return_value = 'B)'
            doc = dict(question='which?', answer='b', choices=['A. a', 'b'], end_time=10)
            sample = dict(video_id='v', video_path=path, conversations=[doc, doc])
            flow = LiveVLMStreamVQA([sample], tmp, .5, model)
            flow.analyze_a_video(sample)
            self.assertEqual([int(call.args[0]) for call in model.append_frame.call_args_list], [0, 5])
            self.assertEqual([rec['pred_choice'] for rec in flow.records], ['B', 'B'])
            formatted = 'Question: which?\nOptions:\nA. a\nB. b\n\nOnly give the best option.'
            model.get_prompt.assert_called_with(formatted, mc=True)

    @torch.inference_mode()
    def test_compressed_clip_repeated_questions_and_resume_encoding(self):
        config = LlavaOnevisionConfig(
            text_config=Qwen2Config(vocab_size=64, hidden_size=16, intermediate_size=24,
                                    num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2),
            vision_feature_layer=-1, vision_feature_select_strategy='full',
            vision_config=dict(model_type='siglip_vision_model', image_size=27, patch_size=1,
                               hidden_size=8, intermediate_size=12, num_hidden_layers=2, num_attention_heads=2))
        model = LlavaOnevisionForConditionalGeneration(config)
        opts = LiveVLMConfig(clip_frame_num=2, cache_size=480, recent_frames=1)
        runtime = LiveVLMRuntime(model, SimpleNamespace(tokenizer=Tokenizer()), opts)
        # Eviction cannot change the current clip's activations at any layer.
        hidden = torch.randn(1, opts.cache_size + 17, config.text_config.hidden_size)
        full, _ = runtime._forward(hidden, [])
        encoded, compact = runtime._forward(hidden, [], encode=True)
        torch.testing.assert_close(encoded, full, rtol=0, atol=0)
        self.assertTrue(all(keys.size(2) == opts.cache_size for keys, _ in compact))
        inputs = dict(question='q', prompt=runtime.get_prompt('Question: q', mc=True))
        runtime.question_answering(inputs, max_new_tokens=2)
        self.assertFalse(runtime.video_cache)
        frame = np.ones((27, 27, 3), dtype=np.uint8)
        runtime.append_frame(frame, 0)
        runtime.append_frame(frame, 1)
        self.assertEqual(runtime.video_cache[0][0].size(2), runtime.prefix_len + 196)
        # A question flushes a partial clip. Its first (duplicate) frame is kept.
        runtime.append_frame(frame, 2)
        first = runtime.question_answering(inputs, max_new_tokens=3)
        self.assertEqual(runtime.video_cache[0][0].size(2), runtime.prefix_len + 392)
        self.assertEqual(runtime.question_answering(inputs, max_new_tokens=3), first)
        runtime.append_frame(frame, 3)
        runtime.flush()
        for keys, values in runtime.video_cache:
            self.assertEqual(keys.shape, values.shape)
            self.assertEqual(keys.size(2), opts.cache_size)
        saved = [(k.clone(), v.clone()) for k, v in runtime.video_cache]
        for ratio in (0., .4, 1.):
            runtime.config = replace(opts, retr_ratio=ratio)
            runtime.question_answering(inputs, max_new_tokens=3)
            torch.testing.assert_close(runtime.video_cache, saved, rtol=0, atol=0)
        runtime.reset()
        self.assertFalse(runtime.pending or runtime.video_cache)


if __name__ == '__main__':
    unittest.main()
